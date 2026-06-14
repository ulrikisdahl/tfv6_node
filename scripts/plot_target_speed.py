#!/usr/bin/env python3
"""Plot the model's predicted target speed against the actual ego speed
over time, using the TFv6 inference log produced by tfv6_node.py when
`waypoint_log_file` is set.

Both signals are recorded at the inference tick rate (default 5 Hz), so
they share the x-axis without resampling. Long pauses in the log
(>2x the median tick interval) are broken with NaN so the line doesn't
draw a spurious diagonal across the gap.

Usage:
    python3 plot_target_speed.py --log /tmp/predicted_waypoints.jsonl
    python3 plot_target_speed.py --log ... --output /tmp/speed.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", required=True, help="JSONL log from tfv6_node.py")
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

    ts_ns = np.asarray([e["stamp_ns"] for e in entries], dtype=np.int64)
    order = np.argsort(ts_ns, kind="stable")
    ts_ns = ts_ns[order]
    actual = np.asarray(
        [entries[i]["speed_mps"] for i in order], dtype=np.float64
    )
    target = np.asarray(
        [
            entries[i].get("target_speed_mps")
            if entries[i].get("target_speed_mps") is not None
            else np.nan
            for i in order
        ],
        dtype=np.float64,
    )

    t_s = (ts_ns - ts_ns[0]) / 1e9
    if len(t_s) > 1:
        median_dt = float(np.median(np.diff(t_s)))
        gap_mask = np.concatenate(([False], np.diff(t_s) > 2 * median_dt))
        # NaN-out the value at the start of each gap so the line breaks.
        actual = np.where(gap_mask, np.nan, actual)
        target = np.where(gap_mask, np.nan, target)

    n_valid_target = int(np.sum(~np.isnan(target)))

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t_s, actual, color="tab:red", linewidth=1.5, label="actual (ego)")
    ax.plot(t_s, target, color="tab:blue", linewidth=1.5,
            label="predicted target")
    ax.set_xlabel("time since first tick [s]")
    ax.set_ylabel("speed [m/s]")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    ax.set_title(
        f"Predicted target vs actual speed  "
        f"({len(entries)} ticks, {n_valid_target} with target speed, "
        f"duration {t_s[-1]:.1f}s)"
    )
    fig.tight_layout()

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=150)
        print(f"Saved figure to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
