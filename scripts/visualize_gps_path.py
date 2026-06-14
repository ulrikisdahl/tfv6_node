#!/usr/bin/env python3
"""Visualize the actual sampled target points from gps_path.npz.

For each "tick" (subsampled along the recorded path), this script mimics the
TP sampling used inside tfv6_node.py (_GpsPath.get_target_points_ego): walk
forward by arc-length from the current pose to each requested distance,
linearly interpolating between consecutive recorded samples. The resulting
world-frame TPs are scattered in the GNSS node's local ENU frame, colored
per lookahead distance (prev/curr/next). The recorded trajectory is drawn
faintly underneath for context.

Usage:
    python3 visualize_gps_path.py --path /path/to/gps_path.npz
    python3 visualize_gps_path.py --path gps_path.npz \\
        --tp-distances 2 4 6 --tick-stride 30
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np


def sample_target_points_world(
    xy: np.ndarray, idx: int, distances: np.ndarray
) -> np.ndarray:
    """Mirror of _GpsPath.get_target_points_ego, but returns world coords.

    Walks forward from xy[idx] along the polyline, accumulating arc length,
    and returns the interpolated (x, y) at each distance. If a distance
    exceeds the remaining path length, the last sample is returned.
    """
    seg_lens = np.linalg.norm(np.diff(xy[idx:], axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    out = np.empty((len(distances), 2))
    for i, d in enumerate(distances):
        if cum[-1] <= d:
            out[i] = xy[-1]
            continue
        k = int(np.searchsorted(cum, d))
        if k <= 0:
            out[i] = xy[idx]
        else:
            t = (d - cum[k - 1]) / (cum[k] - cum[k - 1])
            out[i] = xy[idx + k - 1] + t * (xy[idx + k] - xy[idx + k - 1])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True, help="Path to gps_path.npz")
    p.add_argument(
        "--tp-distances",
        type=float,
        nargs="+",
        default=[2.0, 4.0, 6.0],
        help="Lookahead distances (m) -- must match the node's "
        "target_point_distances_m to be representative",
    )
    p.add_argument(
        "--tick-stride",
        type=int,
        default=30,
        help="Run the TP sampler every Nth recorded sample (at 30 Hz GNSS, "
        "30 => 1 tick/sec; default keeps the plot readable)",
    )
    p.add_argument(
        "--output",
        default="",
        help="If set, save figure to this file instead of showing",
    )
    args = p.parse_args()

    data = np.load(args.path)
    xy = data["xy"]
    ts_ns = data["timestamps_ns"]
    t_s = (ts_ns - ts_ns[0]) / 1e9

    distances = np.asarray(args.tp_distances, dtype=np.float64)
    tick_idx = np.arange(0, len(xy), max(args.tick_stride, 1))
    tps = np.empty((len(tick_idx), len(distances), 2))
    for i, idx in enumerate(tick_idx):
        tps[i] = sample_target_points_world(xy, int(idx), distances)

    arc_m = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    print(
        f"{len(xy)} GNSS samples over {t_s[-1]:.1f}s ({arc_m:.0f}m); "
        f"sampled {len(tick_idx)} TP sets at distances {list(distances)} m"
    )

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.plot(xy[:, 0], xy[:, 1], color="lightgray", linewidth=0.8,
            zorder=1, label="ego trajectory")

    # One random color per tick; the three TPs of a tick share that color.
    # Random (rather than a gradient) so adjacent ticks are visually distinct.
    rng = np.random.default_rng()
    tick_colors = rng.random((len(tick_idx), 3))
    color_per_point = np.repeat(tick_colors, len(distances), axis=0)
    ax.scatter(
        tps[:, :, 0].ravel(), tps[:, :, 1].ravel(),
        c=color_per_point, s=12, alpha=0.85, zorder=3,
    )

    ax.scatter(
        xy[0, 0], xy[0, 1],
        marker="o", s=90, edgecolor="black", facecolor="lime",
        label="start", zorder=5,
    )
    ax.scatter(
        xy[-1, 0], xy[-1, 1],
        marker="s", s=90, edgecolor="black", facecolor="red",
        label="end", zorder=5,
    )

    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title(
        f"Sampled target points ({len(tick_idx)} ticks "
        f"x {len(distances)} TPs, stride={args.tick_stride})"
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()

    if args.output:
        fig.savefig(args.output, dpi=150)
        print(f"Saved figure to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
