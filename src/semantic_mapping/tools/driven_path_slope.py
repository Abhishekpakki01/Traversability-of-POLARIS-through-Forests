#!/usr/bin/env python3
"""Real slope of the driven path, from the recorded LiDAR odometry.

    python3 tools/driven_path_slope.py BAG [BAG ...] [--length 5.0] [--out report.json]

For every pose, the path is followed for --length metres (3D distance along the poses, linearly
interpolated between poses), and the slope is atan(|height change| / horizontal distance) between the
two ends. It is measured along the driving direction only (side slope is not included), in the
odometry frame (z = up), from the vehicle's own motion: it does not use any map.
Where the vehicle reverses, the two ends are close together and the slope means nothing, so stretches
with a straight distance below 90 % of --length are left out (and counted in the report).
"""
import argparse
import json
from pathlib import Path

from nav_msgs.msg import Odometry
import numpy as np

from build_offline_demo import Recording


def path_slopes(xyz, length):
    """Slope (degrees) over ``length`` metres ahead of every pose that has that much path left.

    NaN where the path turns back on itself (straight distance below 90 % of ``length``).
    """
    s = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
    start = np.flatnonzero(s+length <= s[-1])
    end = np.column_stack([np.interp(s[start]+length, s, xyz[:, k]) for k in range(3)])
    d = end-xyz[start]
    slope = np.degrees(np.arctan2(np.abs(d[:, 2]), np.hypot(d[:, 0], d[:, 1])))
    slope[np.linalg.norm(d, axis=1) < .9*length] = np.nan
    return slope, s[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bags', type=Path, nargs='+')
    parser.add_argument('--length', type=float, default=5.)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = {}
    for bag in args.bags:
        recording = Recording(bag)
        xyz = np.array([(o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z)
                        for o in recording.messages('/lidar_odometry', Odometry)])
        recording.db.close()
        slope, total = path_slopes(xyz, args.length)
        turning = int(np.isnan(slope).sum())
        slope = slope[np.isfinite(slope)]
        share = lambda limit: float(100*np.mean(slope >= limit))
        report[bag.name] = dict(poses=len(xyz), path_m=float(total), slope_length_m=args.length,
                                positions=len(slope), left_out_at_reversal=turning, median_deg=float(np.median(slope)),
                                p95_deg=float(np.percentile(slope, 95)), max_deg=float(slope.max()),
                                percent_at_least_10_deg=share(10.), percent_at_least_17_2_deg=share(np.degrees(.3)),
                                percent_at_least_20_deg=share(20.),
                                net_height_change_m=float(xyz[-1, 2]-xyz[0, 2]))
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
