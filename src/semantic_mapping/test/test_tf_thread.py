"""TF must keep arriving while the node's own thread is busy."""
import time

import pytest

rclpy = pytest.importorskip('rclpy')
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.time import Time  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from tf2_ros import Buffer  # noqa: E402

from semantic_mapping.tf_thread import TfThread  # noqa: E402


def test_poses_arrive_while_the_main_thread_never_spins():
    # A __node:= remap, as ros2 launch passes it, must not rename the helper node.
    rclpy.init(args=['--ros-args', '-r', '__node:=renamed'], domain_id=87)
    try:
        talker = rclpy.create_node('talker')
        publisher = talker.create_publisher(TFMessage, '/tf', 10)
        buffer = Buffer()
        tf = TfThread(buffer, 'helper_tf')
        assert tf.node.get_name() == 'helper_tf'
        pose = TransformStamped()
        pose.header.frame_id, pose.child_frame_id = 'map', 'sensor'
        pose.header.stamp.sec = 5
        pose.transform.translation.x, pose.transform.rotation.w = 2., 1.
        deadline = time.monotonic()+10.
        while time.monotonic() < deadline and not buffer.can_transform('map', 'sensor', Time(seconds=5)):
            publisher.publish(TFMessage(transforms=[pose]))
            time.sleep(0.05)
        assert buffer.lookup_transform('map', 'sensor', Time(seconds=5)).transform.translation.x == 2.
        tf.close()
        assert not tf.thread.is_alive()
        talker.destroy_node()
    finally:
        rclpy.shutdown()
