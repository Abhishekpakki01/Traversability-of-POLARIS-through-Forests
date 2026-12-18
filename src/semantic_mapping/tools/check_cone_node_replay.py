#!/usr/bin/env python3
"""Check that cone_semantic_node made the same map as calling the method directly.

    python3 tools/check_cone_node_replay.py RUN_DIR [--device cuda] [--bag DIR] [--out report.json]

RUN_DIR is a cone_semantic_node save_dir recorded with save_every:=1, so the OHM voxels used for
every image are saved. This reads the same images and poses from the bag, runs the model, the
cone visibility and the fusion in the same order without any ROS node, and compares the labels,
observations and confidence after every image. It also times the direct calls.
"""
import argparse
import json
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
import numpy as np
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
import rosbag2_py
from sensor_msgs.msg import Image
from tf2_msgs.msg import TFMessage
import tf2_ros
import torch
import yaml

from semantic_mapping.camera_projection import transform_matrix
from semantic_mapping.cone_semantic_node import DevicePredictor, evidence_arrays
from semantic_mapping.goose_inference import aspect_size, polygon_mask
from semantic_mapping.recorded_calibration import recorded_geometry
from semantic_mapping.semantic_fusion import CLASS_NAMES, SemanticEvidence, visible_in_cone
from semantic_mapping.tartan_camera import quaternion_from_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--bag', type=Path,
                        default=Path.home()/'thesis_data/tartan_drive_2_sample/down_meadows_moving_ros2')
    parser.add_argument('--device', help='default: the device the node used')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run = json.loads((args.run/'settings.json').read_text())
    frames = [json.loads(line) for line in (args.run/'frames.jsonl').read_text().splitlines()]
    needed = {f['image_stamp_ns'] for f in frames}
    shared = Path(get_package_share_directory('semantic_mapping'))
    config = yaml.safe_load((shared/'config/tartan_recorded_calibration.yaml').read_text())
    intrinsic, camera, _ = recorded_geometry(config)

    buffer = tf2_ros.BufferCore(Duration(seconds=600.))
    mount = TransformStamped()
    mount.header.frame_id, mount.child_frame_id = 'vehicle', 'camera'
    t, q = mount.transform.translation, mount.transform.rotation
    t.x, t.y, t.z = map(float, camera[:3, 3])
    q.x, q.y, q.z, q.w = map(float, quaternion_from_matrix(camera[:3, :3]))
    buffer.set_transform_static(mount, 'replay')
    images, bridge = {}, CvBridge()
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(args.bag), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('', ''))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == '/tf':
            for transform in deserialize_message(data, TFMessage).transforms:
                buffer.set_transform(transform, 'replay')
        elif topic == config['image_topic']:
            image = deserialize_message(data, Image)
            stamp = image.header.stamp.sec*10**9+image.header.stamp.nanosec
            if stamp in needed:
                images[stamp] = image

    torch.set_num_threads(run['threads'])
    device = torch.device(args.device or run['device_used'])
    classes = json.loads((shared/'config/goose_classes.json').read_text())['classes']
    groups = [CLASS_NAMES.index(c['group']) for c in classes]
    evidence = SemanticEvidence(run['min_observations'], run['min_confidence'])
    predictor = None
    compared = identical = voxels = label_differs = observation_differs = 0
    largest_confidence, infer = 0., []
    for frame in frames:
        stamp = frame['image_stamp_ns']
        image = images[stamp]
        bgr = bridge.imgmsg_to_cv2(image, 'bgr8')
        height, width = bgr.shape[:2]
        if predictor is None:
            mask = polygon_mask(run['image_mask'], width, height) if run['image_mask'] else None
            predictor = DevicePredictor(Path(run['model_path']).expanduser(), groups, run['threads'],
                                        aspect_size(width, height, run['inference_short_side']),
                                        run['mirror_average'], mask, device)
        start = time.perf_counter()
        probabilities = predictor.predict(bgr)
        infer.append(1000*(time.perf_counter()-start))
        saved = np.load(args.run/'maps'/f'{stamp}.npz')
        keys = saved['occupied_keys'].astype(np.int64)
        centres = (keys+.5)*run['resolution']
        world_camera = transform_matrix(buffer.lookup_transform_core(
            run['fixed_frame'], 'camera', Time.from_msg(image.header.stamp)).transform)
        near = np.flatnonzero(np.linalg.norm(centres-world_camera[:3, 3], axis=1) <= run['cone_reach'])
        shown, pixels = visible_in_cone(centres[near], world_camera, intrinsic, width, height,
                                        run['cone_reach'], run['resolution'], predictor.mask)
        rows, columns = probabilities.shape[:2]
        at = np.clip(np.floor((pixels+.5)*[columns/width, rows/height]).astype(int), 0, [columns-1, rows-1])
        seen = probabilities[at[:, 1], at[:, 0]]
        good = np.isfinite(seen).all(axis=1)
        observations = {tuple(k): p for k, p in zip(keys[near][shown][good].tolist(), seen[good])}
        occupied = frozenset(map(tuple, keys.tolist()))
        evidence.retain_occupied(occupied)
        evidence.update(observations, stamp, occupied)
        got_keys, labels, confidence, counts, _ = evidence_arrays(evidence)
        direct = {tuple(k): (int(a), float(b), int(c)) for k, a, b, c in
                  zip(got_keys.tolist(), labels, confidence, counts)}
        node = {tuple(k): (int(a), float(b), int(c)) for k, a, b, c in
                zip(saved['keys'].tolist(), saved['labels'], saved['confidence'], saved['observations'])}
        every = direct.keys() | node.keys()
        none = (-1, 0., 0)
        a = sum(direct.get(k, none)[0] != node.get(k, none)[0] for k in every)
        c = sum(direct.get(k, none)[2] != node.get(k, none)[2] for k in every)
        both = [abs(direct[k][1]-node[k][1]) for k in direct.keys() & node.keys()]
        largest_confidence = max([largest_confidence]+both)
        compared, voxels = compared+1, voxels+len(every)
        identical += a == 0 and c == 0
        label_differs, observation_differs = label_differs+a, observation_differs+c
    report = dict(run=str(args.run), node_device=run['device_used'], direct_device=str(device), images=compared,
                  maps_with_identical_labels_and_observations=identical, voxels_compared=voxels,
                  different_labels=label_differs, different_observations=observation_differs,
                  largest_confidence_difference=largest_confidence,
                  direct_model_ms=dict(median=float(np.median(infer[1:])), p95=float(np.percentile(infer[1:], 95)))
                  if len(infer) > 1 else None)
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
