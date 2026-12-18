"""Receive TF in its own thread, so a node can do its work in a SingleThreadedExecutor.

Why not a MultiThreadedExecutor: while one callback of a MutuallyExclusiveCallbackGroup runs, the
rclpy MultiThreadedExecutor keeps waking up for other messages or timers of that group that are
ready but not allowed to start. That busy loop competes with the running callback for Python's
global interpreter lock. In the G-VOM node it made one scan take seconds instead of about 40 ms.
"""
import threading

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from tf2_ros import TransformListener


class TfThread:
    """Fills ``buffer`` from /tf and /tf_static using a small helper node and one thread."""

    def __init__(self, buffer, name):
        # use_global_arguments=False: a launch file's __node:= remap must not rename the helper.
        self.node = Node(name, use_global_arguments=False)
        self.listener = TransformListener(buffer, self.node)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, name=name, daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except ExternalShutdownException:
            pass
        except Exception:  # noqa: BLE001 - the context can become invalid during shutdown
            if rclpy.ok():
                raise

    def close(self):
        self.executor.shutdown(timeout_sec=1.0)
        self.thread.join(timeout=2.0)
        if not self.thread.is_alive():
            self.node.destroy_node()
