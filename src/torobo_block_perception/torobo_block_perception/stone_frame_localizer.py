# Copyright 2026 RoboPro27
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Publish an observation-derived stone_frame from front RGB-D."""

import json
import math
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from .stone_localizer_core import (
    STONE_BOX_CORNERS,
    STONE_BOX_EDGES,
    localize_stone,
    project_points,
)


def _stamp_nanoseconds(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def _matrix_quaternion(rotation):
    """Convert a 3x3 rotation matrix to an xyzw quaternion."""
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
            x = 0.25 * scale
            y = (rotation[0, 1] + rotation[1, 0]) / scale
            z = (rotation[0, 2] + rotation[2, 0]) / scale
            w = (rotation[2, 1] - rotation[1, 2]) / scale
        elif index == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
            x = (rotation[0, 1] + rotation[1, 0]) / scale
            y = 0.25 * scale
            z = (rotation[1, 2] + rotation[2, 1]) / scale
            w = (rotation[0, 2] - rotation[2, 0]) / scale
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
            x = (rotation[0, 2] + rotation[2, 0]) / scale
            y = (rotation[1, 2] + rotation[2, 1]) / scale
            z = 0.25 * scale
            w = (rotation[1, 0] - rotation[0, 1]) / scale
    return x, y, z, w


def draw_known_box(debug, result, camera_matrix, predicted=False):
    """Draw the metric cuboid and frame, not the perspective-sensitive ROI."""
    pixels = project_points(result.transform, STONE_BOX_CORNERS, camera_matrix)
    for first, second in STONE_BOX_EDGES:
        if np.isfinite(pixels[[first, second]]).all():
            start = pixels[first]
            end = pixels[second]
            color = (0, 165, 255) if predicted else (0, 255, 0)
            segments = range(0, 8, 2) if predicted else (0,)
            for segment in segments:
                low = segment / 8.0 if predicted else 0.0
                high = (segment + 1) / 8.0 if predicted else 1.0
                cv2.line(
                    debug,
                    tuple(np.rint(start + (end - start) * low).astype(int)),
                    tuple(np.rint(start + (end - start) * high).astype(int)),
                    color,
                    2,
                    cv2.LINE_AA,
                )

    axes = np.array([
        [0.0, 0.0, 0.0],
        [0.20, 0.0, 0.0],
        [0.0, 0.20, 0.0],
        [0.0, 0.0, 0.20],
    ])
    axis_pixels = project_points(result.transform, axes, camera_matrix)
    if np.isfinite(axis_pixels).all():
        origin = tuple(np.rint(axis_pixels[0]).astype(int))
        for endpoint, color in zip(
            axis_pixels[1:], ((0, 0, 255), (0, 255, 0), (255, 0, 0))
        ):
            if predicted:
                color = tuple(int(channel * 0.65) for channel in color)
            cv2.arrowedLine(
                debug,
                origin,
                tuple(np.rint(endpoint).astype(int)),
                color,
                2,
                cv2.LINE_AA,
                tipLength=0.18,
            )


class StoneFrameLocalizer(Node):
    """Localize the stone wall without odometry and broadcast stone_frame."""

    def __init__(self):
        super().__init__("stone_frame_localizer")
        self.declare_parameter("rgb_topic", "/front_camera/color/image_raw")
        self.declare_parameter("depth_topic", "/front_camera/depth/image_rect_raw")
        self.declare_parameter("camera_info_topic", "/front_camera/color/camera_info")
        self.declare_parameter("stone_frame", "stone_frame")
        self.declare_parameter("maximum_sync_age", 0.10)
        self.bridge = CvBridge()
        self.depth = None
        self.depth_stamp_ns = None
        self.camera_matrix = None
        self.camera_frame = "front_d435i_optical_frame"
        self.frame_count = 0
        self.maximum_sync_age_ns = int(
            float(self.get_parameter("maximum_sync_age").value) * 1e9
        )
        self.tf_broadcaster = TransformBroadcaster(self)
        self.status_publisher = self.create_publisher(
            String, "/stone_localization/status", 10
        )
        self.debug_publisher = self.create_publisher(
            Image, "/stone_localization/debug_image", qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo,
            str(self.get_parameter("camera_info_topic").value),
            self.camera_info_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            str(self.get_parameter("depth_topic").value),
            self.depth_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            str(self.get_parameter("rgb_topic").value),
            self.rgb_callback,
            qos_profile_sensor_data,
        )
        self.get_logger().info(
            "stone_frame localization uses RGB-D observations only; "
            "odom and fixed camera height are not used"
        )

    def camera_info_callback(self, message):
        self.camera_matrix = np.asarray(message.k, dtype=np.float64).reshape(3, 3)
        self.camera_frame = message.header.frame_id or self.camera_frame

    def depth_callback(self, message):
        self.depth = np.asarray(
            self.bridge.imgmsg_to_cv2(message, desired_encoding="32FC1"),
            dtype=np.float32,
        ).copy()
        self.depth_stamp_ns = _stamp_nanoseconds(message.header)

    def rgb_callback(self, message):
        if self.depth is None or self.camera_matrix is None:
            return
        stamp_ns = _stamp_nanoseconds(message.header)
        if abs(stamp_ns - self.depth_stamp_ns) > self.maximum_sync_age_ns:
            return
        image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        started = time.perf_counter()
        result = localize_stone(
            image,
            self.depth,
            self.camera_matrix,
            seed=2701 + self.frame_count,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.frame_count += 1
        debug = image.copy()
        status = {
            "detected": result is not None,
            "process_ms": elapsed_ms,
            "uses_odom": False,
            "uses_fixed_camera_height": False,
        }
        if result is not None:
            self.publish_transform(message, result)
            draw_known_box(debug, result, self.camera_matrix)
            status.update({
                "source": result.source,
                "confidence": result.confidence,
                "width_m": result.width,
                "height_m": result.height,
                "plane_residual_m": result.residual,
                "point_count": result.point_count,
                "known_box_support": result.shape_support,
                "square_yaw_symmetry_degrees": 90,
                "proposal_bbox": list(result.bbox),
                "translation_m": result.transform[:3, 3].tolist(),
                "T_camera_stone": result.transform.tolist(),
            })
        cv2.putText(
            debug,
            f"stone_frame {'OK' if result is not None else 'NOT DETECTED'} "
            f"{elapsed_ms:.1f} ms",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0) if result is not None else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        output = self.bridge.cv2_to_imgmsg(debug, encoding="bgr8")
        output.header = message.header
        self.debug_publisher.publish(output)
        self.status_publisher.publish(String(data=json.dumps(status)))

    def publish_transform(self, image_message, result):
        """Broadcast T_camera_stone using the RGB acquisition timestamp."""
        transform = TransformStamped()
        transform.header = image_message.header
        transform.header.frame_id = self.camera_frame
        transform.child_frame_id = str(self.get_parameter("stone_frame").value)
        translation = result.transform[:3, 3]
        transform.transform.translation.x = float(translation[0])
        transform.transform.translation.y = float(translation[1])
        transform.transform.translation.z = float(translation[2])
        x, y, z, w = _matrix_quaternion(result.transform[:3, :3])
        transform.transform.rotation.x = x
        transform.transform.rotation.y = y
        transform.transform.rotation.z = z
        transform.transform.rotation.w = w
        self.tf_broadcaster.sendTransform(transform)


def main(args=None):
    """Run the observation-only stone-frame localization node."""
    rclpy.init(args=args)
    node = StoneFrameLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
