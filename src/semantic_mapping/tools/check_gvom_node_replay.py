#!/usr/bin/env python3
"""Check that gvom_node made the same maps as calling Gvom directly.

    python3 tools/check_gvom_node_replay.py RUN_DIR [--device cuda] [--bag DIR] [--out report.json]

RUN_DIR is a gvom_node save_dir. timing.jsonl gives the scans the node processed and the points at
which it made a map. This reads the same scans and poses from the bag, calls Gvom in the same order
without any ROS node, and compares every saved map (maps/<stamp>.npz) array by array.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
import rosbag2_py
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from tf2_msgs.msg import TFMessage
import tf2_ros

from semantic_mapping.gvom import Gvom, GvomSettings
from semantic_mapping.gvom_node import quaternion_matrix

ARRAYS = ('origin', 'ego', 'state', 'height', 'slope', 'roughness', 'obstacle_density',
          'observed', 'hard', 'soft', 'negative')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--bag', type=Path,
                        default=Path.home()/'thesis_data/tartan_drive_2_sample/down_meadows_moving_ros2')
    parser.add_argument('--device', help='default: the device the node used')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run = json.loads((args.run/'settings.json').read_text())
    entries = [json.loads(line) for line in (args.run/'timing.jsonl').read_text().splitlines()]
    entries = [e for e in entries if e['kind'] in ('scan', 'map')]
    needed = {e['stamp_ns'] for e in entries if e['kind'] == 'scan'}

    buffer = tf2_ros.BufferCore(Duration(seconds=600.))
    mount = TransformStamped()                       # vehicle -> velodyne_1 is identity in this recording
    mount.header.frame_id, mount.child_frame_id = 'vehicle', 'velodyne_1'
    mount.transform.rotation.w = 1.
    buffer.set_transform_static(mount, 'replay')
    clouds = {}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(args.bag), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('', ''))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == '/tf':
            for transform in deserialize_message(data, TFMessage).transforms:
                buffer.set_transform(transform, 'replay')
        elif topic == run['cloud_topic']:
            cloud = deserialize_message(data, PointCloud2)
            stamp = cloud.header.stamp.sec*10**9+cloud.header.stamp.nanosec
            if stamp in needed:
                clouds[stamp] = cloud

    mapper = Gvom(GvomSettings.from_dict(run['settings']), device=args.device or run['device'])
    box = np.array(run['crop_box'], dtype=float).reshape(2, 3) if len(run['crop_box']) == 6 else None
    maps = identical = cells = 0
    state_differs, worst = 0, {name: 0. for name in ARRAYS}
    for entry in entries:
        if entry['kind'] == 'scan':
            cloud = clouds[entry['stamp_ns']]
            tf = buffer.lookup_transform_core(run['odom_frame'], cloud.header.frame_id,
                                              Time.from_msg(cloud.header.stamp)).transform
            raw = read_points(cloud, field_names=('x', 'y', 'z'), skip_nans=True)
            points = np.column_stack([raw['x'], raw['y'], raw['z']]).astype(np.float64)
            if box is not None:
                points = points[~((points >= box[0]) & (points <= box[1])).all(1)]
            origin = np.array([tf.translation.x, tf.translation.y, tf.translation.z])
            mapper.process_pointcloud(points@quaternion_matrix(tf.rotation).T+origin, origin)
            continue
        direct = mapper.combine_maps()
        saved = np.load(args.run/'maps'/f"{entry['stamp_ns']}.npz")
        same = True
        for name in ARRAYS:
            a = saved[name]
            b = np.asarray(getattr(direct, name)).astype(a.dtype)
            if not np.array_equal(a, b, equal_nan=a.dtype.kind == 'f'):
                same = False
                if a.dtype.kind == 'f':
                    if (np.isnan(a) != np.isnan(b)).any():
                        worst[name] = float('inf')
                    else:
                        worst[name] = max(worst[name], float(np.nanmax(np.abs(a-b))))
                else:
                    worst[name] = max(worst[name], float(np.count_nonzero(a != b)))
        maps += 1
        identical += same
        cells += saved['state'].size
        state_differs += int(np.count_nonzero(saved['state'] != np.asarray(direct.state)))
    report = dict(run=str(args.run), node_device=run['device'], direct_device=str(mapper.device),
                  scans=sum(e['kind'] == 'scan' for e in entries), maps=maps, identical_maps=identical,
                  cells=cells, cells_with_different_state=state_differs,
                  largest_difference={k: v for k, v in worst.items() if v})
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
