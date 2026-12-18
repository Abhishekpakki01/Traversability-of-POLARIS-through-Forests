"""ROS 2 node: the camera-cone semantic mapping method, live (offline version: tools/build_offline_demo.py).

The camera is the classifier. For each camera image:

1. take the OHM occupied-voxel map (``/semantic_voxel_map_cpp`` from ohm_occupancy_pose_node)
   built from the LiDAR scan closest in time to the image;
2. look up the camera pose in ``fixed_frame`` through TF at the image time;
3. segment the image with the GOOSE PP-LiteSeg-B model (aspect-preserving input, hood mask);
4. every map voxel within ``cone_reach`` that the camera can see (``visible_in_cone``: in front
   of the camera, inside the image, not hidden behind nearer voxels, not under the mask) takes
   the class probabilities of the pixel it projects to;
5. the per-voxel evidence is accumulated over images (``SemanticEvidence``: at least 2
   observations and 0.6 posterior before a class is shown).

This is the same processing as the offline cone run (artifacts/offline_camera_cone_2026_11_16)
with the same defaults (0.2 m voxels, 20 m reach, 512 px short side, hood mask). Differences
from the offline run: images that arrive while the model is busy are dropped (newest image
wins), and the map is the newest OHM map available for the image time (at most
``max_map_age_seconds`` older; the age is logged), because the live OHM mapper can fall behind
and skip scans.

Publishes
  ~/semantic_map   PointCloud2 of every voxel with camera evidence: x, y, z, rgb (class colour,
                   grey = not yet confident), label, confidence, observations
  ~/segmentation   Image: the class labels drawn over the camera image (if publish_images)
  ~/status         String (JSON counters)

With ``save_dir`` set: frames.jsonl (timing and counts of every processed image),
maps/<image stamp>.npz every ``save_every`` images and at shutdown (camera evidence and the whole
OHM map used), settings.json, counts.json.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import struct
import time

from ament_index_python.packages import get_package_share_directory
import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformException
import torch
from visualization_msgs.msg import Marker

from semantic_mapping.camera_projection import transform_matrix
from semantic_mapping.goose_inference import AspectPredictor, aspect_size, polygon_mask
from semantic_mapping.gvom import pick_device
from semantic_mapping.semantic_fusion import (
    CLASS_NAMES, PALETTE, SemanticEvidence, visible_in_cone, voxel_keys)
from semantic_mapping.tf_thread import TfThread


def ns(stamp):
    return stamp.sec*1_000_000_000+stamp.nanosec


class DevicePredictor(AspectPredictor):
    """AspectPredictor that runs the network on a chosen device (CPU or GPU)."""

    def __init__(self, checkpoint, class_groups, threads, size, mirror, mask, device):
        super().__init__(checkpoint, class_groups, threads, size, mirror, mask)
        self.device = device
        self.model.to(device)
        self.class_groups = self.class_groups.to(device)

    def _grouped(self, image):
        with torch.inference_mode():
            probabilities = self.model(image.to(self.device)).softmax(dim=1)[0]
            grouped = torch.zeros((6,)+probabilities.shape[1:], dtype=probabilities.dtype, device=self.device)
            grouped.index_add_(0, self.class_groups, probabilities)
        return grouped.cpu()


def evidence_arrays(evidence):
    """All voxels with camera evidence as arrays, with the same thresholds as SemanticEvidence.query."""
    if not evidence.voxels:
        return (np.zeros((0, 3), np.int64), np.zeros(0, np.uint8), np.zeros(0, np.float32),
                np.zeros(0, np.uint32), np.zeros((0, 6), np.float32))
    keys = np.array(list(evidence.voxels.keys()), dtype=np.int64)
    values = list(evidence.voxels.values())
    counts = np.stack([v.counts for v in values])
    observations = np.array([v.observations for v in values], dtype=np.uint32)
    posterior = counts/counts.sum(axis=1, keepdims=True)
    best = posterior.argmax(axis=1)
    confidence = posterior[np.arange(len(best)), best].astype(np.float32)
    labels = np.where((observations >= evidence.min_observations) & (confidence >= evidence.min_confidence),
                      best, 0).astype(np.uint8)
    return keys, labels, confidence, observations, posterior.astype(np.float32)


class ConeSemanticNode(Node):
    def __init__(self):
        super().__init__('cone_semantic')
        param = lambda name, default: self.declare_parameter(name, default).value
        shared = Path(get_package_share_directory('semantic_mapping'))
        self.fixed_frame = param('fixed_frame', 'sensor_init')
        self.resolution = param('resolution', 0.2)
        self.cone_reach = param('cone_reach', 20.0)
        self.map_topic = param('map_topic', '/semantic_voxel_map_cpp')
        image_topic = param('image_topic', '/tartan_recorded/camera/image')
        info_topic = param('camera_info_topic', '/tartan_recorded/camera/camera_info')
        # The map used for an image is the newest OHM map at most map_tolerance after the image
        # and at most max_map_age before it (recording time). An image waits at most
        # wait_seconds (wall time) for such a map and its camera pose.
        self.map_tolerance = param('map_tolerance_seconds', 0.1)
        self.max_map_age = param('max_map_age_seconds', 1.0)
        self.wait_seconds = param('wait_seconds', 5.0)
        self.short_side = param('inference_short_side', 512)
        self.mirror = param('mirror_average', False)
        self.mask_path = param('image_mask', str(shared/'config/tartan_image_mask.json'))
        self.min_observations = param('min_observations', 2)
        self.min_confidence = param('min_confidence', 0.6)
        self.publish_images = param('publish_images', True)
        self.save_every = param('save_every', 10)
        save_dir = param('save_dir', '')
        threads = param('threads', 4)
        checkpoint = Path(param('model_path', str(Path.home()/'semantic_map_ws/models/goose/ppliteseg_class_512.pth'))).expanduser()
        if self.resolution <= 0 or self.cone_reach <= 0 or self.map_tolerance < 0 or self.max_map_age < 0:
            raise ValueError('resolution and cone_reach must be positive, map time limits nonnegative')
        torch.set_num_threads(threads)
        self.device = pick_device(param('device', 'auto'))
        classes = json.loads((shared/'config/goose_classes.json').read_text())['classes']
        if [c['id'] for c in classes] != list(range(64)):
            raise ValueError('GOOSE class mapping is incomplete or out of order')
        self.groups = [CLASS_NAMES.index(c['group']) for c in classes]
        self.checkpoint, self.threads = checkpoint, threads
        self.predictor = None          # built at the first image, when the image size is known
        self.evidence = SemanticEvidence(self.min_observations, self.min_confidence)
        self.bridge = CvBridge()
        self.buffer = Buffer(node=self)
        self.tf = TfThread(self.buffer, 'cone_semantic_tf')   # poses arrive in their own thread
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        # Recent OHM maps, kept serialized: (stamp ns, CDR bytes). Converting a large Marker to
        # Python objects is slow, so only the map that an image is fused with is deserialized.
        self.maps = deque(maxlen=20)
        self.pending = deque(maxlen=8)   # images not yet processed: (received wall time, image)
        self.intrinsic = None
        self.frames = 0
        # skipped_older: a newer image was processed first; expired: no map or camera pose within
        # transform_wait_seconds; overflow: more than 8 images waiting.
        self.counts = dict(images=0, processed=0, skipped_older=0, expired=0, overflow=0,
                           maps_received=0, rejected_maps=0)
        self.save_dir = Path(save_dir).expanduser() if save_dir else None
        if self.save_dir:
            (self.save_dir/'maps').mkdir(parents=True, exist_ok=True)
            settings = {name: self.get_parameter(name).value for name in self._parameters if name != 'use_sim_time'}
            settings['device_used'] = str(self.device)
            (self.save_dir/'settings.json').write_text(json.dumps(settings, indent=2)+'\n')
            self.journal = open(self.save_dir/'frames.jsonl', 'a')
        self.create_subscription(Marker, self.map_topic, self.on_map,
                                 QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                                            history=HistoryPolicy.KEEP_LAST), raw=True)
        self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(PointCloud2, '~/semantic_map', latched)
        self.image_pub = self.create_publisher(Image, '~/segmentation', 1)
        self.status_pub = self.create_publisher(String, '~/status', latched)
        wall = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.02, self.tick, clock=wall)
        self.create_timer(1.0, self.publish_status, clock=wall)
        self.get_logger().info(f'Camera-cone semantic mapping on {self.device}: {self.resolution} m voxels, '
                               f'{self.cone_reach} m reach, map from {self.map_topic}')

    # ---- inputs --------------------------------------------------------------------------
    def on_map(self, raw):
        # CDR: 2-byte representation id (0x0001 = little endian), 2 option bytes, then the header
        # stamp (int32 sec, uint32 nanosec). The rest is checked when the map is deserialized.
        if len(raw) < 12 or raw[:2] != b'\x00\x01':
            self.counts['rejected_maps'] += 1
            return
        sec, nanosec = struct.unpack_from('<iI', raw, 4)
        self.maps.append((sec*1_000_000_000+nanosec, bytes(raw)))
        self.counts['maps_received'] += 1

    def map_centres(self, raw):
        marker = deserialize_message(raw, Marker)
        if (marker.header.frame_id != self.fixed_frame or marker.type != Marker.CUBE_LIST
                or abs(marker.scale.x-self.resolution) > 1e-6):
            raise ValueError('Map is not a CUBE_LIST in fixed_frame with the expected resolution')
        return np.array([(p.x, p.y, p.z) for p in marker.points], dtype=np.float64).reshape(-1, 3)

    def on_info(self, info):
        self.intrinsic = np.array(info.k, dtype=np.float64).reshape(3, 3)

    def on_image(self, image):
        self.counts['images'] += 1
        if len(self.pending) == self.pending.maxlen:
            self.counts['overflow'] += 1
        self.pending.append((time.monotonic(), image))

    # ---- scheduling ----------------------------------------------------------------------
    def tick(self):
        if self.future is not None:
            if not self.future.done():
                return
            try:
                self.finish(self.future.result())
            except Exception as error:  # noqa: BLE001 - report and keep running
                self.get_logger().error(f'Cone fusion failed: {error}', throttle_duration_sec=2.0)
            self.future = None
        if not self.pending or self.intrinsic is None:
            return
        maps = list(self.maps)
        stamps = np.array([s for s, _ in maps], dtype=np.int64)
        waiting = list(self.pending)
        # The newest image that has a map (from the LiDAR scan nearest in time) and a camera pose.
        for index in range(len(waiting)-1, -1, -1):
            received, image = waiting[index]
            stamp = ns(image.header.stamp)
            if not len(stamps):
                break
            usable = np.flatnonzero((stamps <= stamp+self.map_tolerance*1e9) &
                                    (stamps >= stamp-self.max_map_age*1e9))
            if not len(usable):
                continue
            best = int(usable[np.argmax(stamps[usable])])
            try:
                world_camera = transform_matrix(self.buffer.lookup_transform(
                    self.fixed_frame, image.header.frame_id, Time.from_msg(image.header.stamp)).transform)
            except TransformException:
                continue
            for _ in range(index+1):
                self.pending.popleft()
            self.counts['skipped_older'] += index
            self.future = self.pool.submit(self.process, image, maps[best], world_camera,
                                           self.intrinsic.copy(), received)
            return
        while self.pending and time.monotonic()-self.pending[0][0] > self.wait_seconds:
            self.pending.popleft()
            self.counts['expired'] += 1

    # ---- work (in the thread pool) -------------------------------------------------------
    def process(self, image, snapshot, world_camera, intrinsic, received):
        started = time.monotonic()
        bgr = self.bridge.imgmsg_to_cv2(image, 'bgr8')
        height, width = bgr.shape[:2]
        if self.predictor is None:
            mask = polygon_mask(self.mask_path, width, height) if self.mask_path else None
            size = aspect_size(width, height, self.short_side) if self.short_side else (512, 512)
            self.predictor = DevicePredictor(self.checkpoint, self.groups, self.threads, size,
                                             self.mirror, mask, self.device)
        t0 = time.perf_counter()
        probabilities = self.predictor.predict(bgr)
        t1 = time.perf_counter()
        map_stamp, raw = snapshot
        centres = self.map_centres(raw)
        t_map = time.perf_counter()
        near = np.flatnonzero(np.linalg.norm(centres-world_camera[:3, 3], axis=1) <= self.cone_reach)
        shown, pixels = visible_in_cone(centres[near], world_camera, intrinsic, width, height,
                                        self.cone_reach, self.resolution, self.predictor.mask)
        rows, columns = probabilities.shape[:2]
        at = np.clip(np.floor((pixels+.5)*[columns/width, rows/height]).astype(int), 0, [columns-1, rows-1])
        voxel_probabilities = probabilities[at[:, 1], at[:, 0]]
        good = np.isfinite(voxel_probabilities).all(axis=1)
        keys = voxel_keys(centres, self.resolution)
        observations = {tuple(k): p for k, p in zip(keys[near][shown][good].tolist(), voxel_probabilities[good])}
        occupied = frozenset(map(tuple, keys.tolist()))
        t2 = time.perf_counter()
        overlay = None
        if self.publish_images:
            labels = probabilities.argmax(axis=2).astype(np.uint8)
            labels[~(np.nan_to_num(probabilities.max(axis=2)) >= self.min_confidence)] = 0
            labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
            overlay = cv2.addWeighted(bgr, .5, PALETTE[labels][:, :, ::-1], .5, 0)
        return dict(header=image.header, image_stamp_ns=ns(image.header.stamp), map_stamp_ns=map_stamp,
                    observations=observations, occupied=occupied, occupied_keys=keys, overlay=overlay,
                    received=received,
                    started=started, infer_ms=1000*(t1-t0), map_ms=1000*(t_map-t1), cone_ms=1000*(t2-t_map),
                    occupied_voxels=len(centres), cone_voxels=len(near), visible_voxels=len(observations))

    # ---- results (main executor) ---------------------------------------------------------
    def finish(self, r):
        t0 = time.perf_counter()
        self.evidence.retain_occupied(r['occupied'])
        updated = self.evidence.update(r['observations'], r['image_stamp_ns'], r['occupied'])
        keys, labels, confidence, observations, posterior = evidence_arrays(self.evidence)
        t1 = time.perf_counter()
        centres = ((keys+.5)*self.resolution).astype(np.float32)
        rgb = PALETTE[labels].astype(np.uint32)
        rgb = ((rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]).view(np.float32)
        fields = [PointField(name=n, offset=4*i, datatype=PointField.FLOAT32, count=1) for i, n in
                  enumerate(('x', 'y', 'z', 'rgb', 'label', 'confidence', 'observations'))]
        header = Header(stamp=r['header'].stamp, frame_id=self.fixed_frame)
        self.map_pub.publish(create_cloud(header, fields, np.column_stack(
            [centres, rgb, labels.astype(np.float32), confidence, observations.astype(np.float32)])))
        if r['overlay'] is not None:
            message = self.bridge.cv2_to_imgmsg(r['overlay'], 'bgr8')
            message.header = r['header']
            self.image_pub.publish(message)
        done = time.monotonic()
        self.frames += 1
        self.counts['processed'] += 1
        class_counts = {name: int(np.count_nonzero(labels == i)) for i, name in enumerate(CLASS_NAMES)}
        if self.save_dir:
            arrays = (r['image_stamp_ns'], keys, labels, confidence, observations, posterior, r['occupied_keys'],
                      r['map_stamp_ns'])
            if self.save_every and self.frames % self.save_every == 0:
                self.save_map(*arrays)
            self.last_arrays = arrays
            row = dict(image_stamp_ns=r['image_stamp_ns'], map_stamp_ns=r['map_stamp_ns'],
                       map_age_ms=(r['image_stamp_ns']-r['map_stamp_ns'])/1e6,
                       wait_ms=1000*(r['started']-r['received']), infer_ms=r['infer_ms'], map_ms=r['map_ms'], cone_ms=r['cone_ms'],
                       fuse_ms=1000*(t1-t0), publish_ms=1000*(done-t0)-1000*(t1-t0),
                       latency_ms=1000*(done-r['received']), occupied_voxels=r['occupied_voxels'],
                       cone_voxels=r['cone_voxels'], visible_voxels=r['visible_voxels'], updated_voxels=updated,
                       voxels_with_evidence=len(keys), class_counts=class_counts)
            self.journal.write(json.dumps(row)+'\n')
            self.journal.flush()

    def save_map(self, stamp, keys, labels, confidence, observations, posterior, occupied_keys, map_stamp):
        # keys/labels/...: voxels with camera evidence; occupied_keys: the whole OHM map used for
        # this image (for terrain analysis), as integer voxel keys (centre = (key + 0.5) * resolution).
        # Written to a temporary file first, so an interrupted save never leaves a damaged map.
        temporary = self.save_dir/f'{stamp}.tmp.npz'
        np.savez_compressed(temporary, keys=keys, resolution=self.resolution,
                            centres=((keys+.5)*self.resolution).astype(np.float32), labels=labels,
                            confidence=confidence, observations=observations, posterior=posterior,
                            class_names=np.array(CLASS_NAMES), occupied_keys=occupied_keys.astype(np.int32),
                            image_stamp_ns=stamp, map_stamp_ns=map_stamp)
        os.replace(temporary, self.save_dir/'maps'/f'{stamp}.npz')

    def publish_status(self):
        self.write_counts()
        self.status_pub.publish(String(data=json.dumps(dict(self.counts, device=str(self.device),
            busy=self.future is not None, voxels_with_evidence=len(self.evidence.voxels)))))

    def write_counts(self):
        if self.save_dir:
            (self.save_dir/'counts.json').write_text(json.dumps(self.counts, indent=2)+'\n')

    def destroy_node(self):
        # Save first: an image may still be in the model, and shutdown must not wait for it.
        if self.save_dir:
            if getattr(self, 'last_arrays', None) is not None:
                self.save_map(*self.last_arrays)
            self.write_counts()
            self.journal.close()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.tf.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ConeSemanticNode()
    executor = SingleThreadedExecutor()   # TF and the model have their own threads (see tf_thread.py)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # ros2 launch sends a second Ctrl+C; it must not interrupt saving the final map.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:  # a second Ctrl+C just before it was ignored
            pass


if __name__ == '__main__':
    main()
