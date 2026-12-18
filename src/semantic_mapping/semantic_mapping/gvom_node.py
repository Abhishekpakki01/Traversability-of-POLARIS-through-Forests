"""ROS 2 node: LiDAR-only G-VOM-style off-road mapping (see gvom.py for the method).

Subscribes to a PointCloud2 and looks up the sensor pose in ``odom_frame`` through TF at each
scan's time stamp. Scans that arrive while the node is busy are dropped (queue of 1), as in a
real-time system; the node counts them. A timer combines the buffered scans and publishes:

  ~/traversability       OccupancyGrid: -1 unobserved, 0 traversable, 50 soft obstacle,
                         100 hard or negative obstacle
  ~/hard_obstacles, ~/soft_obstacles, ~/negative_obstacles, ~/ground_certainty
                         OccupancyGrid: 100 where true, 0 elsewhere
  ~/slope                OccupancyGrid: slope in degrees (capped at 100), -1 where not fitted
  ~/roughness            OccupancyGrid: RMS plane-fit residual in cm (capped at 100), -1 unknown
  ~/height_map           PointCloud2 (x, y, z = height, rgb by state, state, slope, roughness, density)
  ~/voxels               PointCloud2 of occupied voxels (x, y, z, density, hits), if publish_voxels

With ``save_dir`` set, every map is also saved as maps/<stamp>.npz and the timing of every scan
and map update is appended to timing.jsonl.
"""
from array import array
from dataclasses import fields
import json
import os
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.time import Time
from rclpy.duration import Duration
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud, read_points
from tf2_ros import Buffer, TransformException
import torch

from semantic_mapping.gvom import STATES, Gvom, GvomSettings
from semantic_mapping.tf_thread import TfThread


# Colours of STATES: unobserved grey, traversable green, soft amber, hard red, negative purple.
STATE_RGB = np.array([(190 << 16) | (190 << 8) | 185, (20 << 16) | (165 << 8) | 20, (245 << 16) | (185 << 8) | 21,
                      (208 << 16) | (60 << 8) | 60, (155 << 16) | (63 << 8) | 208], dtype=np.uint32)


def quaternion_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class GvomNode(Node):
    def __init__(self):
        super().__init__('gvom')
        defaults = GvomSettings()
        values = {}
        for f in fields(GvomSettings):
            values[f.name] = self.declare_parameter(f.name, getattr(defaults, f.name)).value
        self.settings = GvomSettings.from_dict(values)
        self.cloud_topic = self.declare_parameter('cloud_topic', '/velodyne_1/velodyne_points').value
        self.odom_frame = self.declare_parameter('odom_frame', 'sensor_init').value
        device = self.declare_parameter('device', 'auto').value
        threads = int(self.declare_parameter('threads', 4).value)
        rate = float(self.declare_parameter('map_rate', 10.).value)
        # How long a scan waits for its pose in TF (wall-clock seconds). 0.2 s is enough in real
        # time; slow playback needs longer, because the next recorded pose arrives later.
        self.tf_timeout = float(self.declare_parameter('tf_timeout', 0.2).value)
        box = list(self.declare_parameter('crop_box', [0.]).value)
        self.publish_voxels = bool(self.declare_parameter('publish_voxels', False).value)
        save_dir = self.declare_parameter('save_dir', '').value
        if threads > 0:
            torch.set_num_threads(threads)
        self.crop = None
        if len(box) == 6:
            self.crop = np.array(box, dtype=float).reshape(2, 3)
            if (self.crop[0] >= self.crop[1]).any():
                raise ValueError('crop_box is [xmin, ymin, zmin, xmax, ymax, zmax] in the sensor frame')
        self.mapper = Gvom(self.settings, device=device)
        self.get_logger().info(f'G-VOM on {self.mapper.device}, {self.settings}')

        self.tf_buffer = Buffer()
        # TF has its own thread, so poses keep arriving while a scan waits or is processed. Scans and
        # map updates share the main thread and never overlap.
        self.tf = TfThread(self.tf_buffer, 'gvom_tf')
        # Best effort works with every sensor driver but can lose large scans on the way. Reliable
        # delivery needs a reliable publisher, e.g. the recorded playback.
        reliable = bool(self.declare_parameter('reliable_scans', False).value)
        qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(PointCloud2, self.cloud_topic, self.on_cloud, qos)
        names = ('traversability', 'hard_obstacles', 'soft_obstacles', 'negative_obstacles',
                 'ground_certainty', 'slope', 'roughness')
        self.grids = {n: self.create_publisher(OccupancyGrid, f'~/{n}', 1) for n in names}
        self.height_pub = self.create_publisher(PointCloud2, '~/height_map', 1)
        self.voxel_pub = self.create_publisher(PointCloud2, '~/voxels', 1)
        self.create_timer(1./rate, self.on_timer)

        self.save_dir = Path(os.path.expanduser(save_dir)) if save_dir else None
        if self.save_dir:
            (self.save_dir/'maps').mkdir(parents=True, exist_ok=True)
            (self.save_dir/'settings.json').write_text(json.dumps(dict(
                settings=values, device=str(self.mapper.device), threads=threads, map_rate=rate,
                tf_timeout=self.tf_timeout, reliable_scans=reliable,
                crop_box=box, cloud_topic=self.cloud_topic, odom_frame=self.odom_frame), indent=2)+'\n')
            self.timing = open(self.save_dir/'timing.jsonl', 'a')
        self.pending, self.last_stamp, self.counts = False, None, dict(scans=0, no_pose=0, maps=0)

    def log(self, **entry):
        if self.save_dir:
            self.timing.write(json.dumps(entry)+'\n')
            self.timing.flush()

    def on_cloud(self, cloud):
        received = time.perf_counter()
        try:
            tf = self.tf_buffer.lookup_transform(self.odom_frame, cloud.header.frame_id,
                                                 Time.from_msg(cloud.header.stamp), Duration(seconds=self.tf_timeout))
        except TransformException as error:
            self.counts['no_pose'] += 1
            self.get_logger().warn(f'No pose for scan: {error}', throttle_duration_sec=5.)
            self.log(kind='no_pose', t=received, stamp_ns=cloud.header.stamp.sec*10**9+cloud.header.stamp.nanosec,
                     wait_ms=1000*(time.perf_counter()-received))
            return
        posed = time.perf_counter()
        raw = read_points(cloud, field_names=('x', 'y', 'z'), skip_nans=True)
        points = np.column_stack([raw['x'], raw['y'], raw['z']]).astype(np.float64)
        if self.crop is not None:
            points = points[~((points >= self.crop[0]) & (points <= self.crop[1])).all(1)]
        t = tf.transform.translation
        rotation = quaternion_matrix(tf.transform.rotation)
        origin = np.array([t.x, t.y, t.z])
        start = time.perf_counter()
        info = self.mapper.process_pointcloud(points@rotation.T+origin, origin)
        done = time.perf_counter()
        self.counts['scans'] += 1
        self.pending, self.last_stamp = True, cloud.header.stamp
        # t: when the callback started (seconds, perf_counter); wait_ms: waiting for the pose in TF;
        # read_ms: message to point array; total_ms = wait_ms + read_ms + process_ms.
        self.log(kind='scan', t=received, wait_ms=1000*(posed-received), read_ms=1000*(start-posed),
                 stamp_ns=cloud.header.stamp.sec*10**9+cloud.header.stamp.nanosec,
                 process_ms=1000*(done-start), total_ms=1000*(done-received), **info)

    def grid(self, name, values, maps, stamp):
        msg = OccupancyGrid()
        msg.header.frame_id, msg.header.stamp = self.odom_frame, stamp
        msg.info.resolution = float(maps.resolution)
        msg.info.width = msg.info.height = values.shape[0]
        msg.info.origin.position.x, msg.info.origin.position.y = map(float, maps.origin[:2])
        msg.info.origin.position.z = float(maps.ego[2]-self.settings.ground_to_lidar_height)
        msg.info.origin.orientation.w = 1.
        msg.data = array('b', np.clip(values, -1, 100).astype(np.int8).T.tobytes())   # row-major, x fastest
        self.grids[name].publish(msg)

    def on_timer(self):
        if not self.pending:
            return
        self.pending = False
        start = time.perf_counter()
        maps = self.mapper.combine_maps()
        combined = time.perf_counter()
        stamp = self.last_stamp
        state = maps.state
        trav = np.full(state.shape, -1, dtype=np.int16)
        trav[state == STATES.index('traversable')] = 0
        trav[state == STATES.index('soft_obstacle')] = 50
        trav[np.isin(state, [STATES.index('hard_obstacle'), STATES.index('negative_obstacle')])] = 100
        self.grid('traversability', trav, maps, stamp)
        for name, mask in (('hard_obstacles', maps.hard), ('soft_obstacles', maps.soft),
                           ('negative_obstacles', maps.negative), ('ground_certainty', maps.observed)):
            self.grid(name, np.where(mask, 100, 0), maps, stamp)
        self.grid('slope', np.where(np.isfinite(maps.slope), np.degrees(np.nan_to_num(maps.slope)), -1), maps, stamp)
        rough_cm = 100*np.sqrt(np.nan_to_num(maps.roughness, nan=0.))
        self.grid('roughness', np.where(np.isfinite(maps.roughness), rough_cm, -1), maps, stamp)
        self.publish_height(maps, stamp)
        if self.publish_voxels:
            self.publish_voxel_cloud(maps, stamp)
        published = time.perf_counter()
        self.counts['maps'] += 1
        stamp_ns = stamp.sec*10**9+stamp.nanosec
        if self.save_dir:
            np.savez_compressed(self.save_dir/'maps'/f'{stamp_ns}.npz', origin=maps.origin,
                                resolution=maps.resolution, ego=maps.ego, state=state,
                                height=maps.height.astype(np.float32), slope=maps.slope.astype(np.float32),
                                roughness=maps.roughness.astype(np.float32),
                                obstacle_density=maps.obstacle_density.astype(np.float32),
                                observed=maps.observed, hard=maps.hard, soft=maps.soft, negative=maps.negative)
        saved = time.perf_counter()
        self.log(kind='map', t=start, stamp_ns=stamp_ns, combine_ms=1000*(combined-start),
                 publish_ms=1000*(published-combined), save_ms=1000*(saved-published), scans_so_far=self.counts['scans'],
                 no_pose_so_far=self.counts['no_pose'])

    def publish_height(self, maps, stamp):
        ix, iy = np.nonzero(maps.observed)
        x = maps.origin[0]+(ix+.5)*maps.resolution
        y = maps.origin[1]+(iy+.5)*maps.resolution
        state = maps.state[ix, iy]
        rgb = STATE_RGB[state].view(np.float32)
        cols = [x, y, maps.height[ix, iy], rgb, state.astype(np.float32),
                np.nan_to_num(maps.slope[ix, iy]), np.nan_to_num(maps.roughness[ix, iy]),
                np.nan_to_num(maps.obstacle_density[ix, iy], nan=-1.)]
        names = ('x', 'y', 'z', 'rgb', 'state', 'slope', 'roughness', 'density')
        self.height_pub.publish(self.cloud(names, cols, stamp))

    def publish_voxel_cloud(self, maps, stamp):
        v = maps.voxels
        cols = [v['centres'][:, 0], v['centres'][:, 1], v['centres'][:, 2], v['density'], v['hits'].astype(np.float32)]
        self.voxel_pub.publish(self.cloud(('x', 'y', 'z', 'density', 'hits'), cols, stamp))

    def cloud(self, names, cols, stamp):
        header = PointCloud2().header
        header.frame_id, header.stamp = self.odom_frame, stamp
        point_fields = [PointField(name=n, offset=4*i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(names)]
        return create_cloud(header, point_fields, np.column_stack(cols).astype(np.float32))

    def destroy_node(self):
        # Save first: a second Ctrl+C from ros2 launch can interrupt the rest.
        if self.save_dir:
            (self.save_dir/'counts.json').write_text(json.dumps(self.counts, indent=2)+'\n')
            self.timing.close()
        self.tf.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = GvomNode()
    executor = SingleThreadedExecutor()   # TF has its own thread (see tf_thread.py)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:  # a second Ctrl+C from ros2 launch
            pass


if __name__ == '__main__':
    main()
