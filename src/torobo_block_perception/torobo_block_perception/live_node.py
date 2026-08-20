#!/usr/bin/env python3
"""Live ROS 2 castle-block state display using the selected offline method."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
import traceback

from ament_index_python.packages import (
    PackageNotFoundError,
    get_package_share_directory,
)
import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time as RosTime
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from torobo_block_perception.block_robustness import (  # noqa: E402
    BLOCK_ACQUIRING,
    BLOCK_LOCKED,
    BLOCK_LOST,
    BLOCK_MOVING,
    BLOCK_PREDICTED,
    TemporalBlockEstimator,
    non_overlapping_candidate_indices,
)
from torobo_block_perception.dataset import (  # noqa: E402
    BLOCK_DIMS,
    block_corners,
    project,
)
from torobo_block_perception.geometry import (  # noqa: E402
    classify_state,
    cuboid_footprint,
    estimate_pose,
    extract_depth,
)
from torobo_block_perception.occlusion import (  # noqa: E402
    classify_projected_visibility,
)
from torobo_block_perception.stone_robustness import (  # noqa: E402
    STONE_ACQUIRING,
    STONE_LOCKED,
    STONE_LOST,
    STONE_PREDICTED,
    TemporalStoneEstimator,
    build_block_exclusion_mask,
)
from torobo_block_perception.tracking import (  # noqa: E402
    MultiObjectTracker,
    TrackDetection,
)
from torobo_block_perception.yolo_torchscript import TorchscriptYolo  # noqa: E402
from torobo_block_perception.stone_frame_localizer import draw_known_box  # noqa: E402
from torobo_block_perception.stone_localizer_core import localize_stone  # noqa: E402


BOX_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
STATE_COLORS = {
    "CLEAR_REMAINING": (0, 220, 0),
    "CLEAR_FALLEN": (140, 140, 140),
    "AMBIGUOUS": (0, 165, 255),
}
PREDICTION_COLORS = {
    "OCCLUDED_PREDICTED": (255, 80, 255),
    "DETECTOR_MISSED_PREDICTED": (255, 180, 0),
    "OUT_OF_VIEW_PREDICTED": (96, 96, 96),
}


@dataclass
class BlockMemory:
    """Last real observation retained while a track is temporarily hidden."""

    class_id: int
    class_name: str
    transform_fixed: np.ndarray | None
    transform_stone: np.ndarray
    remaining_state: str
    yolo_confidence: float
    pose_confidence: float
    combined_confidence: float
    pose_residual_m: float
    depth_point_count: int
    last_observed_frame: int
    temporal_state: str
    temporal_uncertainty_m: float
    temporal_effective_observations: float
    temporal_stable_observations: int
    temporal_epoch: int


def stamp_nanoseconds(message):
    """Return one ROS message timestamp as integer nanoseconds."""
    return message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec


def strict_json_value(value):
    """Recursively replace non-finite diagnostics with JSON ``null``."""
    if isinstance(value, dict):
        return {key: strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json_value(item) for item in value]
    if isinstance(value, (float, np.floating)):
        converted = float(value)
        return converted if math.isfinite(converted) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def prediction_age_fields(age_seconds, period_seconds, observation_accepted):
    """Return JSON-safe prediction age without converting infinity to int."""
    if observation_accepted:
        return 0, 0.0
    age_seconds = float(age_seconds)
    if not math.isfinite(age_seconds):
        # A rejected cold-start observation has no previous accepted pose and
        # therefore no meaningful prediction age yet.
        return None, None
    age_seconds = max(0.0, age_seconds)
    period_seconds = max(float(period_seconds), 1e-6)
    return int(math.ceil(age_seconds / period_seconds)), age_seconds


def depth_image_metres(image, encoding, depth_scale_m=0.001):
    """Normalize Gazebo / RealSense depth encodings to float32 metres."""
    array = np.asarray(image)
    normalized = str(encoding).upper()
    if normalized in {"16UC1", "MONO16"}:
        return array.astype(np.float32) * float(depth_scale_m)
    if normalized == "32FC1":
        return array.astype(np.float32, copy=True)
    raise ValueError(
        f"unsupported depth encoding {encoding!r}; expected 16UC1 or 32FC1"
    )


def transform_message_matrix(message):
    """Convert geometry_msgs/Transform to a homogeneous matrix."""
    translation = message.translation
    quaternion = message.rotation
    vector = np.array([
        quaternion.x, quaternion.y, quaternion.z, quaternion.w
    ], dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if length < 1e-12:
        raise ValueError("TF contains a zero-length quaternion")
    x_value, y_value, z_value, w_value = vector / length
    rotation = np.array([
        [
            1.0 - 2.0 * (y_value * y_value + z_value * z_value),
            2.0 * (x_value * y_value - z_value * w_value),
            2.0 * (x_value * z_value + y_value * w_value),
        ],
        [
            2.0 * (x_value * y_value + z_value * w_value),
            1.0 - 2.0 * (x_value * x_value + z_value * z_value),
            2.0 * (y_value * z_value - x_value * w_value),
        ],
        [
            2.0 * (x_value * z_value - y_value * w_value),
            2.0 * (y_value * z_value + x_value * w_value),
            1.0 - 2.0 * (x_value * x_value + y_value * y_value),
        ],
    ])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = [translation.x, translation.y, translation.z]
    return transform


def valid_estimate(estimate):
    """Apply the geometric gate selected by the offline experiment."""
    if estimate is None:
        return False
    camera = estimate.transform_camera[:3, 3]
    stone = estimate.transform_stone[:3, 3]
    return bool(
        np.isfinite(camera).all()
        and np.isfinite(stone).all()
        and 0.35 <= camera[2] <= 6.0
        and np.all(np.abs(stone[:2]) <= 1.50)
        and -0.45 <= stone[2] <= 1.85
        and estimate.confidence >= 0.06
    )


def draw_cuboid_transform(
    image, transform_camera, camera_matrix, color, dashed=False
):
    """Reproject a complete estimated cuboid onto the RGB image."""
    camera = type("Camera", (), {"matrix": camera_matrix})
    pixels = project(block_corners(transform_camera), camera)
    for first, second in BOX_EDGES:
        if np.isfinite(pixels[[first, second]]).all():
            start = pixels[first]
            end = pixels[second]
            if dashed:
                for segment in range(0, 8, 2):
                    first_point = start + (end - start) * (segment / 8.0)
                    second_point = start + (end - start) * ((segment + 1) / 8.0)
                    cv2.line(
                        image,
                        tuple(np.rint(first_point).astype(int)),
                        tuple(np.rint(second_point).astype(int)),
                        color,
                        2,
                        cv2.LINE_AA,
                    )
            else:
                cv2.line(
                    image,
                    tuple(np.rint(start).astype(int)),
                    tuple(np.rint(end).astype(int)),
                    color,
                    2,
                    cv2.LINE_AA,
                )
    return pixels


def draw_cuboid(image, estimate, camera_matrix, color):
    """Backwards-compatible wrapper for an observed pose estimate."""
    return draw_cuboid_transform(
        image, estimate.transform_camera, camera_matrix, color
    )


def draw_target(image, pixel):
    """Draw the red TARGET reticle used by the offline videos."""
    x_value, y_value = np.rint(pixel).astype(int)
    cv2.circle(image, (x_value, y_value), 12, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.line(image, (x_value - 16, y_value), (x_value + 16, y_value),
             (0, 0, 255), 1, cv2.LINE_AA)
    cv2.line(image, (x_value, y_value - 16), (x_value, y_value + 16),
             (0, 0, 255), 1, cv2.LINE_AA)


class BlockStateLiveNode(Node):
    """Infer block cuboids and state while the simulator is manually driven."""

    def __init__(self):
        super().__init__("block_state_live")
        # OpenCV otherwise creates one worker per host core in addition to
        # Torch / BLAS workers.  That oversubscribes the CPU badly enough to
        # starve camera and teleoperation callbacks while inference is busy.
        cv2.setNumThreads(1)
        try:
            package_share = Path(
                get_package_share_directory("torobo_block_perception")
            )
        except PackageNotFoundError:
            package_share = Path(__file__).resolve().parents[1]
        self.declare_parameter(
            "model_path",
            str(
                package_share
                / "models"
                / "yolo26s_blocks_seg_cpu_416.torchscript.pt"
            ),
        )
        self.declare_parameter("rgb_topic", "/rear_camera/color/image_raw")
        self.declare_parameter(
            "depth_topic", "/rear_camera/depth/image_rect_raw"
        )
        self.declare_parameter(
            "camera_info_topic", "/rear_camera/color/camera_info"
        )
        self.declare_parameter("confidence", 0.25)
        self.declare_parameter("inference_hz", 4.0)
        self.declare_parameter("maximum_sync_age", 0.10)
        self.declare_parameter("depth_scale_m", 0.001)
        self.declare_parameter("uncertainty_m", 0.035)
        self.declare_parameter("torch_threads", 4)
        self.declare_parameter("occlusion_hold_seconds", 5.0)
        self.declare_parameter("occluder_depth_margin_m", 0.05)
        self.declare_parameter("occluder_ratio", 0.15)
        self.declare_parameter("target_pose_confidence", 0.65)
        self.declare_parameter("target_minimum_stone_center_z_m", 0.055)
        self.declare_parameter("block_hold_seconds", 5.0)
        self.declare_parameter("block_fusion_window_seconds", 8.0)
        self.declare_parameter("block_fusion_maximum_observations", 32)
        self.declare_parameter("block_minimum_lock_observations", 4)
        self.declare_parameter(
            "block_minimum_effective_observations", 1.7
        )
        self.declare_parameter("block_minimum_stable_observations", 3)
        self.declare_parameter("block_lock_uncertainty_m", 0.050)
        self.declare_parameter("block_lock_innovation_m", 0.050)
        self.declare_parameter(
            "block_lock_rotation_uncertainty_deg", 12.0
        )
        self.declare_parameter("block_translation_gate_m", 0.105)
        self.declare_parameter("block_movement_gate_m", 0.120)
        self.declare_parameter("block_cumulative_movement_gate_m", 0.080)
        self.declare_parameter("block_rotation_movement_gate_deg", 35.0)
        self.declare_parameter(
            "block_movement_rotation_consistency_deg", 60.0
        )
        self.declare_parameter(
            "block_movement_confirmation_observations", 3
        )
        self.declare_parameter("block_minimum_anchor_purity", 0.35)
        self.declare_parameter(
            "block_minimum_anchor_pose_confidence", 0.30
        )
        self.declare_parameter("block_maximum_anchor_residual_m", 0.018)
        self.declare_parameter("block_minimum_anchor_points", 80)
        self.declare_parameter("block_duplicate_center_gate_m", 0.19)
        self.declare_parameter("target_block_uncertainty_m", 0.055)
        self.declare_parameter("stone_fixed_frame", "odom")
        self.declare_parameter("stone_tf_timeout_seconds", 0.035)
        self.declare_parameter("stone_exclusion_mode", "depth_cluster")
        self.declare_parameter("stone_exclusion_dilation", 7)
        self.declare_parameter("stone_hold_seconds", 2.0)
        self.declare_parameter("stone_lost_uncertainty_m", 0.14)
        self.declare_parameter("stone_fusion_window_seconds", 12.0)
        self.declare_parameter("stone_fusion_maximum_observations", 48)
        self.declare_parameter("stone_minimum_lock_observations", 4)
        self.declare_parameter("stone_minimum_effective_observations", 2.2)
        self.declare_parameter("stone_minimum_stable_observations", 3)
        self.declare_parameter("stone_lock_uncertainty_m", 0.045)
        self.declare_parameter("stone_lock_innovation_m", 0.035)
        self.declare_parameter("stone_lock_yaw_uncertainty_deg", 4.5)
        self.declare_parameter("stone_translation_gate_m", 0.18)
        self.declare_parameter("stone_rotation_gate_deg", 18.0)
        self.declare_parameter("stone_reinitialize_seconds", 8.0)
        self.declare_parameter(
            "stone_relocalization_translation_gate_m", 0.075
        )
        self.declare_parameter(
            "stone_relocalization_rotation_gate_deg", 12.0
        )
        self.declare_parameter(
            "stone_minimum_relocalization_anchor_observations", 2
        )

        self.model = TorchscriptYolo(
            str(self.get_parameter("model_path").value),
            float(self.get_parameter("confidence").value),
            int(self.get_parameter("torch_threads").value),
        )
        self.period = 1.0 / max(
            0.2, float(self.get_parameter("inference_hz").value)
        )
        self.maximum_sync_age_ns = int(
            float(self.get_parameter("maximum_sync_age").value) * 1e9
        )
        self.depth_scale_m = float(
            self.get_parameter("depth_scale_m").value
        )
        self.uncertainty = float(self.get_parameter("uncertainty_m").value)
        self.occluder_depth_margin = float(
            self.get_parameter("occluder_depth_margin_m").value
        )
        self.occluder_ratio = float(
            self.get_parameter("occluder_ratio").value
        )
        # Kept as a declared/read parameter so existing launch commands do
        # not break.  Temporal targeting deliberately uses the current
        # quality-qualified absolute-anchor gate below instead of this old,
        # poorly calibrated single-frame score.
        self.legacy_target_pose_confidence = float(
            self.get_parameter("target_pose_confidence").value
        )
        self.target_minimum_stone_center_z = float(
            self.get_parameter("target_minimum_stone_center_z_m").value
        )
        self.target_block_uncertainty = float(
            self.get_parameter("target_block_uncertainty_m").value
        )
        self.stone_fixed_frame = str(
            self.get_parameter("stone_fixed_frame").value
        ).lstrip("/")
        self.stone_tf_timeout = float(
            self.get_parameter("stone_tf_timeout_seconds").value
        )
        self.stone_exclusion_mode = str(
            self.get_parameter("stone_exclusion_mode").value
        )
        self.stone_exclusion_dilation = int(
            self.get_parameter("stone_exclusion_dilation").value
        )
        rgb_topic = str(self.get_parameter("rgb_topic").value)
        self.camera_label = (
            "REAR" if "/rear_camera/" in rgb_topic else "FRONT"
        )
        self.bridge = CvBridge()
        self.depth = None
        self.depth_stamp_ns = None
        self.camera_matrix = None
        self.camera_size = None
        self.last_inference = 0.0
        self.last_tf_warning = 0.0
        self.last_pipeline_error = 0.0
        self.last_tf_mode = "unavailable"
        self.frame_count = 0
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.stone_estimator = TemporalStoneEstimator(
            hold_seconds=float(
                self.get_parameter("stone_hold_seconds").value
            ),
            lost_uncertainty_m=float(
                self.get_parameter("stone_lost_uncertainty_m").value
            ),
            window_seconds=float(
                self.get_parameter("stone_fusion_window_seconds").value
            ),
            maximum_observations=int(
                self.get_parameter(
                    "stone_fusion_maximum_observations"
                ).value
            ),
            minimum_lock_observations=int(
                self.get_parameter("stone_minimum_lock_observations").value
            ),
            minimum_effective_observations=float(
                self.get_parameter(
                    "stone_minimum_effective_observations"
                ).value
            ),
            minimum_stable_observations=int(
                self.get_parameter(
                    "stone_minimum_stable_observations"
                ).value
            ),
            lock_uncertainty_m=float(
                self.get_parameter("stone_lock_uncertainty_m").value
            ),
            lock_innovation_m=float(
                self.get_parameter("stone_lock_innovation_m").value
            ),
            lock_yaw_uncertainty_deg=float(
                self.get_parameter(
                    "stone_lock_yaw_uncertainty_deg"
                ).value
            ),
            translation_gate_m=float(
                self.get_parameter("stone_translation_gate_m").value
            ),
            rotation_gate_deg=float(
                self.get_parameter("stone_rotation_gate_deg").value
            ),
            reinitialize_seconds=float(
                self.get_parameter("stone_reinitialize_seconds").value
            ),
            relocalization_translation_gate_m=float(
                self.get_parameter(
                    "stone_relocalization_translation_gate_m"
                ).value
            ),
            relocalization_rotation_gate_deg=float(
                self.get_parameter(
                    "stone_relocalization_rotation_gate_deg"
                ).value
            ),
            minimum_relocalization_anchor_observations=int(
                self.get_parameter(
                    "stone_minimum_relocalization_anchor_observations"
                ).value
            ),
        )
        maximum_misses = max(1, int(math.ceil(
            float(self.get_parameter("occlusion_hold_seconds").value)
            / self.period
        )))
        # Association in stone_frame remains stable while the robot moves and
        # therefore survives much larger image motion than IoU-only tracking.
        self.tracker = MultiObjectTracker(
            "hungarian",
            maximum_misses=maximum_misses,
            gate_m=0.30,
            iou_weight=1.0,
            distance_gate_iou_override=0.15,
        )
        self.memories = {}
        self.block_estimators = {}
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
        self.image_publisher = self.create_publisher(
            Image, "block_state/live_image", qos_profile_sensor_data
        )
        self.state_publisher = self.create_publisher(
            String, "block_state/blocks", 10
        )
        self.status_publisher = self.create_publisher(
            String, "block_state/status", 10
        )
        self.get_logger().info(
            "live block state ready: segmentation + metric Depth + "
            "block-excluded partial/prior 600x600x199 mm stone fit + "
            f"fixed-frame temporal fusion ({self.stone_fixed_frame}) + "
            "observable-axis known 218.5x210x292 mm block fit + "
            "piecewise-static fixed-frame block fusion; "
            f"RGB={self.get_parameter('rgb_topic').value}; "
            "targets require a converged current observation; no Gazebo GT"
        )

    def camera_info_callback(self, message):
        self.camera_matrix = np.asarray(message.k, dtype=np.float64).reshape(3, 3)
        self.camera_size = (int(message.height), int(message.width))

    def depth_callback(self, message):
        try:
            raw_depth = self.bridge.imgmsg_to_cv2(
                message, desired_encoding="passthrough"
            )
            depth = depth_image_metres(
                raw_depth, message.encoding, self.depth_scale_m
            )
            if self.camera_size is not None and depth.shape != self.camera_size:
                raise ValueError(
                    "depth must be aligned to the RGB CameraInfo resolution: "
                    f"depth={depth.shape}, camera={self.camera_size}"
                )
            self.depth = depth
            self.depth_stamp_ns = stamp_nanoseconds(message)
        except Exception as error:
            self.get_logger().error(f"Depth conversion failed: {error}")

    def camera_pose_at(self, header):
        """Look up T_fixed_camera at the RGB acquisition time."""
        camera_frame = str(header.frame_id).lstrip("/")
        if not camera_frame:
            return None
        try:
            stamped = self.tf_buffer.lookup_transform(
                self.stone_fixed_frame,
                camera_frame,
                RosTime.from_msg(header.stamp),
                timeout=Duration(seconds=self.stone_tf_timeout),
            )
            self.last_tf_mode = "image_stamp"
            return transform_message_matrix(stamped.transform)
        except Exception as exact_error:
            # TF and image callbacks share the ROS executor.  If the transform
            # at this exact stamp has not been dispatched yet, use the latest
            # available pose rather than blocking the image callback.
            try:
                stamped = self.tf_buffer.lookup_transform(
                    self.stone_fixed_frame,
                    camera_frame,
                    RosTime(),
                    timeout=Duration(seconds=self.stone_tf_timeout),
                )
                latest_stamp_ns = stamp_nanoseconds(stamped)
                image_stamp_ns = (
                    header.stamp.sec * 1_000_000_000
                    + header.stamp.nanosec
                )
                if (
                    latest_stamp_ns <= 0
                    or abs(latest_stamp_ns - image_stamp_ns)
                    > self.maximum_sync_age_ns
                ):
                    raise RuntimeError(
                        "latest TF is not time-aligned with the RGB frame"
                    )
                self.last_tf_mode = "latest_fallback"
                return transform_message_matrix(stamped.transform)
            except Exception as latest_error:
                error = f"exact={exact_error}; latest={latest_error}"
            self.last_tf_mode = "unavailable"
            now = time.monotonic()
            if now - self.last_tf_warning >= 5.0:
                self.get_logger().warning(
                    f"stone fusion TF unavailable "
                    f"{self.stone_fixed_frame}<-{camera_frame}: {error}"
                )
                self.last_tf_warning = now
            return None

    def localize_stone_observation(
        self,
        image,
        detections,
        camera_pose,
        stamp_seconds,
    ):
        """Mask foreground blocks, bootstrap, then refine from the fused prior."""
        exclusion = build_block_exclusion_mask(
            detections,
            self.depth,
            self.stone_exclusion_dilation,
            self.stone_exclusion_mode,
        )
        prior = self.stone_estimator.preview(camera_pose, stamp_seconds)
        seed = 2701 + self.frame_count
        if prior is None:
            # Start conservatively with the original full-face fit.  If an
            # occluder split the visible wall, allow the known-size partial fit.
            bootstrap = build_block_exclusion_mask(
                detections, self.depth, 1, "mask"
            )
            observation = localize_stone(
                image,
                self.depth,
                self.camera_matrix,
                seed,
                bootstrap.valid_stone_mask,
                None,
                "legacy",
            )
            if observation is None or not getattr(
                observation, "absolute_anchor", False
            ):
                direct_anchor = localize_stone(
                    image,
                    self.depth,
                    self.camera_matrix,
                    seed + 1000,
                    exclusion.valid_stone_mask,
                    None,
                    "known_fit",
                )
                if direct_anchor is not None and (
                    observation is None
                    or getattr(direct_anchor, "absolute_anchor", False)
                ):
                    observation = direct_anchor
        else:
            observation = localize_stone(
                image,
                self.depth,
                self.camera_matrix,
                seed,
                exclusion.valid_stone_mask,
                prior,
                "prior_icp",
            )
            if observation is None or not getattr(
                observation, "absolute_anchor", False
            ):
                # A prior-only single-face fit validates motion but cannot add
                # independent information or establish a fresh lock.  Retry
                # the direct known-size fit with the minimally masked image;
                # prefer it only when it independently anchors the centre.
                bootstrap = build_block_exclusion_mask(
                    detections, self.depth, 1, "mask"
                )
                direct_anchor = localize_stone(
                    image,
                    self.depth,
                    self.camera_matrix,
                    seed + 1000,
                    bootstrap.valid_stone_mask,
                    None,
                    "known_fit",
                )
                if direct_anchor is not None and getattr(
                    direct_anchor, "absolute_anchor", False
                ):
                    observation = direct_anchor
        valid_depth = int((
            np.isfinite(self.depth)
            & (self.depth >= 0.35)
            & (self.depth <= 6.0)
        ).sum())
        exclusion_ratio = exclusion.excluded_pixels / max(1, valid_depth)
        tracked = self.stone_estimator.update(
            observation,
            stamp_seconds,
            camera_pose,
            exclusion_ratio,
        )
        return tracked, exclusion

    def localization_from_track(self, tracked):
        """Adapt a temporal result to the existing stone drawing interface."""
        template = tracked.observation or self.stone_estimator.last_observation
        if tracked.transform is None or template is None:
            return None
        return replace(
            template,
            transform=tracked.transform.copy(),
            confidence=float(tracked.confidence),
            source=tracked.source,
        )

    def prune_memories(self):
        """Remove detailed poses after the corresponding tracker expires."""
        active_ids = {track.track_id for track in self.tracker.tracks}
        self.memories = {
            track_id: memory
            for track_id, memory in self.memories.items()
            if track_id in active_ids
        }
        self.block_estimators = {
            track_id: estimator
            for track_id, estimator in self.block_estimators.items()
            if track_id in active_ids
        }

    def new_block_estimator(self):
        """Build one independently converging, movable-block estimator."""
        return TemporalBlockEstimator(
            hold_seconds=float(
                self.get_parameter("block_hold_seconds").value
            ),
            window_seconds=float(
                self.get_parameter("block_fusion_window_seconds").value
            ),
            maximum_observations=int(
                self.get_parameter(
                    "block_fusion_maximum_observations"
                ).value
            ),
            minimum_lock_observations=int(
                self.get_parameter(
                    "block_minimum_lock_observations"
                ).value
            ),
            minimum_effective_observations=float(
                self.get_parameter(
                    "block_minimum_effective_observations"
                ).value
            ),
            minimum_stable_observations=int(
                self.get_parameter(
                    "block_minimum_stable_observations"
                ).value
            ),
            lock_uncertainty_m=float(
                self.get_parameter("block_lock_uncertainty_m").value
            ),
            lock_innovation_m=float(
                self.get_parameter("block_lock_innovation_m").value
            ),
            lock_rotation_uncertainty_deg=float(
                self.get_parameter(
                    "block_lock_rotation_uncertainty_deg"
                ).value
            ),
            translation_gate_m=float(
                self.get_parameter("block_translation_gate_m").value
            ),
            movement_gate_m=float(
                self.get_parameter("block_movement_gate_m").value
            ),
            cumulative_movement_gate_m=float(
                self.get_parameter(
                    "block_cumulative_movement_gate_m"
                ).value
            ),
            rotation_movement_gate_deg=float(
                self.get_parameter(
                    "block_rotation_movement_gate_deg"
                ).value
            ),
            movement_rotation_consistency_deg=float(
                self.get_parameter(
                    "block_movement_rotation_consistency_deg"
                ).value
            ),
            movement_confirmation_observations=int(
                self.get_parameter(
                    "block_movement_confirmation_observations"
                ).value
            ),
            minimum_anchor_purity=float(
                self.get_parameter("block_minimum_anchor_purity").value
            ),
            minimum_anchor_pose_confidence=float(
                self.get_parameter(
                    "block_minimum_anchor_pose_confidence"
                ).value
            ),
            maximum_anchor_residual_m=float(
                self.get_parameter(
                    "block_maximum_anchor_residual_m"
                ).value
            ),
            minimum_anchor_points=int(
                self.get_parameter("block_minimum_anchor_points").value
            ),
        )

    def refresh_block_track_predictions(
        self, camera_pose, tracked_stone, stone, stamp_seconds
    ):
        """Project fused blocks before association in the current image.

        This makes the bbox term refer to the current camera pose instead of
        the previous frame and prevents vertically adjacent, same-colour
        blocks from exchanging IDs when one raw single-face centre is biased.
        A suspected / confirmed moving block keeps its last raw tracker state
        so the static prior does not pull association back to the old wall.
        """
        camera = type("Camera", (), {"matrix": self.camera_matrix})
        for track in self.tracker.tracks:
            estimator = self.block_estimators.get(track.track_id)
            if estimator is None or estimator.motion_pending or (
                estimator.motion_candidates
            ):
                continue
            transform_camera, transform_stone = estimator.preview(
                camera_pose, tracked_stone.fixed_transform, stamp_seconds
            )
            if transform_stone is not None:
                track.state[:3] = transform_stone[:3, 3]
            if transform_camera is None and transform_stone is not None:
                transform_camera = stone.transform @ transform_stone
            if transform_camera is None:
                continue
            pixels = project(block_corners(transform_camera), camera)
            if not np.isfinite(pixels).all():
                continue
            low = pixels.min(axis=0)
            high = pixels.max(axis=0)
            if np.all(high > low):
                track.bbox = np.r_[low, high]

    def suppress_overlapping_block_candidates(self, accepted, track_ids):
        """Remove weaker cuboids that would physically penetrate a peer."""
        if len(accepted) < 2:
            return accepted
        positions = [item[3].transform_stone[:3, 3] for item in accepted]
        class_ids = [item[1].class_id for item in accepted]
        scores = []
        for _, detection, observation, estimate, _, result in accepted:
            uncertainty = (
                result.uncertainty_m
                if math.isfinite(result.uncertainty_m) else 0.25
            )
            scores.append(
                1.0 * float(result.observation_accepted)
                + 0.55 * float(result.observation_absolute_anchor)
                + 0.30 * float(result.locked)
                + float(observation.purity)
                + float(detection.confidence * estimate.confidence)
                + 0.10 * min(result.effective_observations, 4.0)
                - uncertainty
            )
        kept = set(non_overlapping_candidate_indices(
            positions,
            class_ids,
            scores,
            float(self.get_parameter("block_duplicate_center_gate_m").value),
        ))
        for index, item in enumerate(accepted):
            if index not in kept:
                track_id = int(track_ids[item[0]])
                self.memories.pop(track_id, None)
                # The rejected physical duplicate must not keep collecting
                # evidence invisibly and later reappear already LOCKED.
                self.block_estimators.pop(track_id, None)
        rejected_track_ids = {
            int(track_ids[item[0]])
            for index, item in enumerate(accepted)
            if index not in kept
        }
        # Remove the association hypothesis as well.  Otherwise the hidden
        # loser can steal the sole real detection on the next frame and make
        # the kept block start acquiring again under a different ID.
        self.tracker.remove_track_ids(rejected_track_ids)
        return [item for index, item in enumerate(accepted) if index in kept]

    def publish_failure(
        self, message, image, reason, started, stone_result=None
    ):
        """Publish a visible diagnostic instead of silently dropping frames."""
        self.tracker.update([])
        self.prune_memories()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        cv2.rectangle(image, (0, 0), (image.shape[1], 54), (24, 24, 24), -1)
        cv2.putText(image, "BLOCK STATE: NOT READY", (8, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(image, reason, (8, 44), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 165, 255), 1, cv2.LINE_AA)
        self.publish_outputs(
            message, image, [], reason, elapsed_ms, False, stone_result
        )

    def rgb_callback(self, message):
        """Keep the ROS subscription alive even if one frame is malformed."""
        started = time.perf_counter()
        try:
            self.process_rgb_frame(message)
        except Exception as error:
            now = time.monotonic()
            if now - self.last_pipeline_error >= 1.0:
                self.get_logger().error(
                    "block-state frame failed but processing will continue: "
                    f"{type(error).__name__}: {error}\n"
                    f"{traceback.format_exc()}"
                )
                self.last_pipeline_error = now
            try:
                image = self.bridge.imgmsg_to_cv2(
                    message, desired_encoding="bgr8"
                ).copy()
                self.publish_failure(
                    message,
                    image,
                    f"frame error: {type(error).__name__}",
                    started,
                )
            except Exception as publish_error:
                # This is already the rare nested failure path.  Do not use
                # the outer error's rate-limit timestamp, which would hide it.
                self.get_logger().error(
                    "failed to publish frame-error diagnostic: "
                    f"{type(publish_error).__name__}: {publish_error}"
                )

    def process_rgb_frame(self, message):
        """Run one throttled RGB-D inference frame."""
        now = time.monotonic()
        if now - self.last_inference < self.period:
            return
        if self.depth is None or self.camera_matrix is None:
            return
        if abs(stamp_nanoseconds(message) - self.depth_stamp_ns) > self.maximum_sync_age_ns:
            return
        self.last_inference = now
        started = time.perf_counter()
        try:
            image = self.bridge.imgmsg_to_cv2(
                message, desired_encoding="bgr8"
            ).copy()
        except Exception as error:
            self.get_logger().error(f"RGB conversion failed: {error}")
            return
        if image.shape[:2] != self.depth.shape:
            self.publish_failure(
                message,
                image,
                (
                    "RGB/depth resolution mismatch; use aligned depth: "
                    f"rgb={image.shape[:2]} depth={self.depth.shape}"
                ),
                started,
            )
            return

        self.frame_count += 1
        try:
            detections = self.model.infer(image)
        except Exception as error:
            self.get_logger().error(f"TorchScript inference failed: {error}")
            self.publish_failure(message, image, "YOLO inference error", started)
            return

        stamp_seconds = stamp_nanoseconds(message) / 1e9
        camera_pose = self.camera_pose_at(message.header)
        tracked_stone, _ = self.localize_stone_observation(
            image,
            detections,
            camera_pose,
            stamp_seconds,
        )
        stone = self.localization_from_track(tracked_stone)
        if stone is None or tracked_stone.state == STONE_LOST:
            self.publish_failure(
                message,
                image,
                "stone frame LOST; move for a clear view",
                started,
                tracked_stone,
            )
            return

        self.refresh_block_track_predictions(
            camera_pose, tracked_stone, stone, stamp_seconds
        )

        raw_accepted = []
        for detection_index, detection in enumerate(detections):
            try:
                observation = extract_depth(
                    self.depth,
                    self.camera_matrix,
                    detection.bbox,
                    "segmentation",
                    detection.mask,
                )
                estimate = estimate_pose(
                    observation,
                    stone.transform,
                    "known_cuboid_fit",
                    self.frame_count * 100 + detection_index,
                )
            except Exception as error:
                self.get_logger().warning(
                    f"block candidate {detection_index} geometry failed: "
                    f"{error}"
                )
                continue
            if not valid_estimate(estimate):
                continue
            raw_accepted.append((
                detection_index, detection, observation, estimate
            ))

        track_input = [TrackDetection(
            detection_index,
            detection.class_id,
            detection.bbox,
            estimate.transform_stone[:3, 3],
            detection.confidence * estimate.confidence,
        ) for detection_index, detection, _, estimate in raw_accepted]
        track_ids = self.tracker.update(track_input, dt=self.period)
        accepted = []
        track_lookup = {
            track.track_id: track for track in self.tracker.tracks
        }
        for detection_index, detection, observation, raw_estimate in raw_accepted:
            track_id = int(track_ids[detection_index])
            estimator = self.block_estimators.get(track_id)
            if estimator is None:
                estimator = self.new_block_estimator()
                self.block_estimators[track_id] = estimator
            estimate = raw_estimate
            try:
                prior_camera, _ = estimator.preview(
                    camera_pose,
                    tracked_stone.fixed_transform,
                    stamp_seconds,
                )
                if prior_camera is not None and not bool(
                    getattr(raw_estimate, "absolute_anchor", False)
                ):
                    # A partial face cannot locate its tangential centre.
                    # Refit it against the converged known cuboid, but keep
                    # it validation-only unless it exposes independent edges.
                    refined = estimate_pose(
                        observation,
                        stone.transform,
                        "known_cuboid_fit",
                        self.frame_count * 100 + detection_index + 50_000,
                        prior_transform_camera=prior_camera,
                    )
                    if valid_estimate(refined):
                        estimate = refined
                block_result = estimator.update(
                    estimate,
                    stamp_seconds,
                    camera_pose,
                    tracked_stone.fixed_transform,
                    observation.purity,
                    detection.confidence,
                )
            except Exception as error:
                self.get_logger().warning(
                    f"block track {track_id} fusion failed: {error}"
                )
                continue
            displayed = estimate
            if (
                block_result.transform_camera is not None
                and block_result.transform_stone is not None
            ):
                displayed = replace(
                    estimate,
                    transform_camera=block_result.transform_camera.copy(),
                    transform_stone=block_result.transform_stone.copy(),
                    footprint=cuboid_footprint(
                        block_result.transform_stone, BLOCK_DIMS
                    ),
                )
                track = track_lookup.get(track_id)
                if track is not None:
                    track.state[:3] = block_result.transform_stone[:3, 3]
            block_uncertainty = (
                block_result.uncertainty_m
                if math.isfinite(block_result.uncertainty_m)
                else 0.20
            )
            state = classify_state(
                displayed,
                observation,
                "cuboid",
                math.sqrt(
                    self.uncertainty ** 2
                    + tracked_stone.uncertainty_m ** 2
                    + block_uncertainty ** 2
                ),
            )
            accepted.append((
                detection_index,
                detection,
                observation,
                displayed,
                state,
                block_result,
            ))
        accepted = self.suppress_overlapping_block_candidates(
            accepted, track_ids
        )
        stone_targetable = bool(
            tracked_stone.state == STONE_LOCKED
            and tracked_stone.observation_accepted
            and self.last_tf_mode == "image_stamp"
            and tracked_stone.uncertainty_m
            <= float(self.get_parameter("stone_lock_uncertainty_m").value)
            and tracked_stone.yaw_uncertainty_deg
            <= float(
                self.get_parameter("stone_lock_yaw_uncertainty_deg").value
            )
            and tracked_stone.innovation_m
            <= float(self.get_parameter("stone_lock_innovation_m").value)
            and tracked_stone.effective_observations
            >= float(
                self.get_parameter(
                    "stone_minimum_effective_observations"
                ).value
            )
            and tracked_stone.stable_observations
            >= int(
                self.get_parameter(
                    "stone_minimum_stable_observations"
                ).value
            )
        )
        blocks = self.draw_results(
            image,
            accepted,
            track_ids,
            stone,
            tracked_stone,
            stone_targetable,
            camera_pose,
            stamp_seconds,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        observed_count = sum(
            block["visibility"] == "OBSERVED" for block in blocks
        )
        predicted_count = len(blocks) - observed_count
        detail = (
            f"{tracked_stone.state} observed={observed_count} "
            f"predicted={predicted_count}"
            if blocks else (
                f"{tracked_stone.state}; "
                "no accepted or remembered block candidates"
            )
        )
        self.publish_outputs(
            message,
            image,
            blocks,
            detail,
            elapsed_ms,
            tracked_stone.locked,
            tracked_stone,
        )

    def draw_results(
        self,
        image,
        accepted,
        track_ids,
        stone,
        tracked_stone,
        stone_targetable,
        camera_pose,
        stamp_seconds,
    ):
        """Draw temporally fused observations and conservative predictions."""
        labels = []
        blocks = []
        observed_track_ids = set()
        observed_positions = []
        for (
            detection_index,
            detection,
            observation,
            estimate,
            state,
            block_result,
        ) in accepted:
            color = STATE_COLORS[state]
            if detection.mask is not None:
                overlay = np.zeros_like(image)
                overlay[detection.mask] = color
                image[:] = cv2.addWeighted(image, 1.0, overlay, 0.20, 0.0)
            step = max(1, len(observation.pixels) // 250)
            for x_value, y_value in observation.pixels[::step]:
                cv2.circle(image, (int(x_value), int(y_value)), 1,
                           (255, 0, 255), -1)
            x1, y1, x2, y2 = np.rint(detection.bbox).astype(int)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 1)
            block_locked = block_result.state == BLOCK_LOCKED
            pixels = draw_cuboid_transform(
                image,
                estimate.transform_camera,
                self.camera_matrix,
                color,
                dashed=not block_locked,
            )
            targetable = bool(
                stone_targetable
                and block_locked
                and block_result.observation_accepted
                and block_result.observation_absolute_anchor
                and state == "CLEAR_REMAINING"
                and block_result.uncertainty_m
                <= self.target_block_uncertainty
                and block_result.rotation_uncertainty_deg
                <= float(
                    self.get_parameter(
                        "block_lock_rotation_uncertainty_deg"
                    ).value
                )
                and block_result.effective_observations
                >= float(
                    self.get_parameter(
                        "block_minimum_effective_observations"
                    ).value
                )
                and block_result.stable_observations
                >= int(
                    self.get_parameter(
                        "block_minimum_stable_observations"
                    ).value
                )
                and estimate.transform_stone[2, 3]
                >= self.target_minimum_stone_center_z
            )
            if targetable and np.isfinite(pixels).all():
                camera = type("Camera", (), {"matrix": self.camera_matrix})
                centre = project(
                    estimate.transform_camera[None, :3, 3], camera
                )[0]
                if np.isfinite(centre).all():
                    draw_target(image, centre)
            track_id = int(track_ids[detection_index])
            observed_track_ids.add(track_id)
            stone_position = estimate.transform_stone[:3, 3]
            observed_positions.append((detection.class_id, stone_position.copy()))
            camera_position = estimate.transform_camera[:3, 3]
            combined_confidence = float(
                detection.confidence * estimate.confidence
            )
            age_frames, age_seconds = prediction_age_fields(
                block_result.age_seconds,
                self.period,
                block_result.observation_accepted,
            )
            if block_result.observation_accepted:
                # A rejected raw mask may still be drawn as a dashed
                # diagnostic, but it must not refresh the remembered 3D
                # observation or extend its public hold lifetime.
                self.memories[track_id] = BlockMemory(
                    class_id=int(detection.class_id),
                    class_name=detection.class_name,
                    transform_fixed=(
                        None if block_result.transform_fixed is None
                        else block_result.transform_fixed.copy()
                    ),
                    transform_stone=estimate.transform_stone.copy(),
                    remaining_state=state,
                    yolo_confidence=float(detection.confidence),
                    pose_confidence=float(estimate.confidence),
                    combined_confidence=combined_confidence,
                    pose_residual_m=float(estimate.residual_m),
                    depth_point_count=int(estimate.point_count),
                    last_observed_frame=self.frame_count,
                    temporal_state=block_result.state,
                    temporal_uncertainty_m=float(
                        block_result.uncertainty_m
                    ),
                    temporal_effective_observations=float(
                        block_result.effective_observations
                    ),
                    temporal_stable_observations=int(
                        block_result.stable_observations
                    ),
                    temporal_epoch=int(block_result.epoch),
                )
            labels.append((color, (
                f"ID {track_id} "
                f"{block_result.state.removeprefix('BLOCK_')} "
                f"{detection.class_name} {state} "
                f"e{block_result.effective_observations:.1f}/"
                f"s{block_result.stable_observations} "
                f"sig={block_result.uncertainty_m * 1000.0:.0f}mm"
            )))
            blocks.append({
                "track_id": track_id,
                "color": detection.class_name,
                "position_camera_m": camera_position.tolist(),
                "position_stone_m": stone_position.tolist(),
                "rotation_camera_from_block": (
                    estimate.transform_camera[:3, :3].tolist()
                ),
                "visibility": (
                    "OBSERVED"
                    if block_result.observation_accepted
                    else "REJECTED_OBSERVATION_PREDICTED"
                ),
                "state_source": block_result.source,
                "remaining_state": state,
                "targetable": targetable,
                "prediction_age_frames": age_frames,
                "prediction_age_seconds": age_seconds,
                "occluder_ratio": 0.0,
                "yolo_confidence": float(detection.confidence),
                "pose_confidence": float(estimate.confidence),
                # Temporal LOCK and the quality-qualified absolute-anchor gate
                # replace the old raw single-frame confidence threshold.
                "target_pose_confidence_required": float(
                    self.get_parameter(
                        "block_minimum_anchor_pose_confidence"
                    ).value
                ),
                "target_minimum_stone_center_z_m": (
                    self.target_minimum_stone_center_z
                ),
                "target_block_uncertainty_m": (
                    self.target_block_uncertainty
                ),
                "combined_confidence": combined_confidence,
                "pose_residual_m": float(estimate.residual_m),
                "depth_point_count": int(estimate.point_count),
                "block_pose_state": block_result.state,
                "block_pose_locked": bool(block_result.locked),
                "block_pose_observation_accepted": bool(
                    block_result.observation_accepted
                ),
                "block_pose_absolute_anchor": bool(
                    block_result.observation_absolute_anchor
                ),
                "block_pose_uncertainty_m": float(
                    block_result.uncertainty_m
                ),
                "block_pose_rotation_uncertainty_deg": float(
                    block_result.rotation_uncertainty_deg
                ),
                "block_pose_effective_observations": float(
                    block_result.effective_observations
                ),
                "block_pose_accepted_observations": int(
                    block_result.accepted_observations
                ),
                "block_pose_rejected_observations": int(
                    block_result.rejected_observations
                ),
                "block_pose_stable_observations": int(
                    block_result.stable_observations
                ),
                "block_pose_innovation_m": float(
                    block_result.innovation_m
                ),
                "block_pose_motion_candidates": int(
                    block_result.motion_candidate_observations
                ),
                "block_pose_epoch": int(block_result.epoch),
                "block_pose_observable_axes": [
                    bool(value) for value in getattr(
                        estimate, "observable_axes", (False, False, False)
                    )
                ],
                "block_pose_prior_constrained_axes": [
                    bool(value) for value in getattr(
                        estimate,
                        "prior_constrained_axes",
                        (False, False, False),
                    )
                ],
                "block_pose_face_support_counts": [
                    int(value) for value in getattr(
                        estimate, "face_support_counts", (0, 0, 0)
                    )
                ],
                "block_pose_visible_spans_m": np.asarray(
                    getattr(estimate, "visible_spans_m", np.zeros(3))
                ).tolist(),
                "position_fixed_m": (
                    None if block_result.transform_fixed is None
                    else block_result.transform_fixed[:3, 3].tolist()
                ),
            })

        self.prune_memories()
        for track in self.tracker.tracks:
            if track.track_id in observed_track_ids or track.misses <= 0:
                continue
            memory = self.memories.get(track.track_id)
            estimator = self.block_estimators.get(track.track_id)
            if memory is None or estimator is None:
                continue
            prediction = estimator.update(
                None,
                stamp_seconds,
                camera_pose,
                tracked_stone.fixed_transform,
            )
            if (
                prediction.state == BLOCK_LOST
                or prediction.transform_camera is None
                or prediction.transform_stone is None
            ):
                continue
            # Do not draw a stale ghost if association created a new observed
            # track at essentially the same stone-frame position.
            if any(
                class_id == memory.class_id
                and np.linalg.norm(
                    position - prediction.transform_stone[:3, 3]
                ) < 0.12
                for class_id, position in observed_positions
            ):
                continue

            transform_stone = prediction.transform_stone
            transform_camera = prediction.transform_camera
            evidence = classify_projected_visibility(
                transform_camera,
                self.camera_matrix,
                self.depth,
                self.occluder_depth_margin,
                self.occluder_ratio,
            )
            color = PREDICTION_COLORS[evidence.visibility]
            if evidence.bbox is not None:
                draw_cuboid_transform(
                    image,
                    transform_camera,
                    self.camera_matrix,
                    color,
                    dashed=True,
                )
            age_frames = int(track.misses)
            age_seconds = float(prediction.age_seconds)
            predicted_confidence = float(prediction.confidence)
            short_visibility = {
                "OCCLUDED_PREDICTED": "OCCLUDED",
                "DETECTOR_MISSED_PREDICTED": "MISSED",
                "OUT_OF_VIEW_PREDICTED": "OUT_OF_VIEW",
            }[evidence.visibility]
            labels.append((color, (
                f"ID {track.track_id} PRED {short_visibility} "
                f"age={age_seconds:.1f}s c={predicted_confidence:.2f}"
            )))
            blocks.append({
                "track_id": int(track.track_id),
                "color": memory.class_name,
                "position_camera_m": transform_camera[:3, 3].tolist(),
                "position_stone_m": transform_stone[:3, 3].tolist(),
                "rotation_camera_from_block": (
                    transform_camera[:3, :3].tolist()
                ),
                "visibility": evidence.visibility,
                "state_source": prediction.source,
                "remaining_state": memory.remaining_state,
                # A remembered, currently invisible block must never become
                # a fire command merely because its old state was remaining.
                "targetable": False,
                "prediction_age_frames": age_frames,
                "prediction_age_seconds": age_seconds,
                "occluder_ratio": float(evidence.occluder_ratio),
                "projected_bbox": (
                    list(evidence.bbox) if evidence.bbox is not None else None
                ),
                "yolo_confidence": memory.yolo_confidence,
                "pose_confidence": memory.pose_confidence,
                "combined_confidence": predicted_confidence,
                "pose_residual_m": memory.pose_residual_m,
                "depth_point_count": memory.depth_point_count,
                "block_pose_state": prediction.state,
                "block_pose_locked": False,
                "block_pose_observation_accepted": False,
                "block_pose_absolute_anchor": False,
                "block_pose_uncertainty_m": float(
                    prediction.uncertainty_m
                ),
                "block_pose_rotation_uncertainty_deg": float(
                    prediction.rotation_uncertainty_deg
                ),
                "block_pose_effective_observations": float(
                    prediction.effective_observations
                ),
                "block_pose_accepted_observations": int(
                    prediction.accepted_observations
                ),
                "block_pose_rejected_observations": int(
                    prediction.rejected_observations
                ),
                "block_pose_stable_observations": int(
                    prediction.stable_observations
                ),
                "block_pose_innovation_m": float(prediction.innovation_m),
                "block_pose_motion_candidates": int(
                    prediction.motion_candidate_observations
                ),
                "block_pose_epoch": int(prediction.epoch),
                "position_fixed_m": (
                    None if prediction.transform_fixed is None
                    else prediction.transform_fixed[:3, 3].tolist()
                ),
            })

        # Keep the same metric stone cuboid and top-centre stone_frame origin.
        # A dashed amber cuboid means the pose is still acquiring or is being
        # propagated through a dropout; only a solid green lock can target.
        stone_predicted = tracked_stone.state != STONE_LOCKED
        draw_known_box(
            image, stone, self.camera_matrix, predicted=stone_predicted
        )
        stone_color = (
            (0, 255, 0)
            if tracked_stone.state == STONE_LOCKED
            else (0, 165, 255)
        )
        labels.insert(0, (stone_color, (
            f"STONE: {tracked_stone.state.removeprefix('STONE_')} "
            f"n={tracked_stone.accepted_observations}/"
            f"e{tracked_stone.effective_observations:.1f}/"
            f"s{tracked_stone.stable_observations} "
            f"d={tracked_stone.innovation_m * 1000.0:.0f}mm "
            f"sig={tracked_stone.uncertainty_m * 1000.0:.0f}mm "
            f"yaw={tracked_stone.yaw_uncertainty_deg:.1f}deg"
        )))

        panel_height = min(image.shape[0], 28 + 16 * len(labels))
        cv2.rectangle(image, (0, 0), (image.shape[1], panel_height),
                      (24, 24, 24), -1)
        cv2.putText(
            image,
            f"{self.camera_label}  GREEN=LOCKED DASHED=ACQ/PRED red=TARGET",
            (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
            (255, 255, 255), 1, cv2.LINE_AA
        )
        for index, (color, label) in enumerate(labels):
            cv2.putText(image, label, (7, 34 + 16 * index),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1,
                        cv2.LINE_AA)
        return blocks

    def publish_outputs(
        self,
        message,
        image,
        blocks,
        detail,
        elapsed_ms,
        stone_ok=False,
        stone_result=None,
    ):
        output = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
        output.header = message.header
        self.image_publisher.publish(output)
        payload = {
            "header": {
                "frame_id": message.header.frame_id,
                "stamp_ns": stamp_nanoseconds(message),
            },
            "method": (
                "stone_fixed_frame_temporal_then_observable_known_cuboid_"
                "piecewise_static_block_temporal_fusion"
            ),
            "camera": self.camera_label.lower(),
            "stone_frame_valid": bool(stone_ok),
            "stone": self.stone_diagnostics(stone_result),
            "detail": detail,
            "process_ms": float(elapsed_ms),
            "algorithm_uses_ground_truth": False,
            "blocks": blocks,
        }
        encoded = json.dumps(
            strict_json_value(payload),
            separators=(",", ":"),
            allow_nan=False,
        )
        self.state_publisher.publish(String(data=encoded))
        observed_count = sum(
            block["visibility"] == "OBSERVED" for block in blocks
        )
        predicted_count = sum(
            block["visibility"].endswith("_PREDICTED") for block in blocks
        )
        status = {
            "camera": self.camera_label.lower(),
            "stone_frame_valid": bool(stone_ok),
            "stone": self.stone_diagnostics(stone_result),
            # Keep accepted_blocks as the count of real current observations
            # for compatibility with existing monitoring scripts.
            "accepted_blocks": observed_count,
            "tracked_blocks": len(blocks),
            "predicted_blocks": predicted_count,
            "occluded_blocks": sum(
                block["visibility"] == "OCCLUDED_PREDICTED"
                for block in blocks
            ),
            "targetable_blocks": sum(block["targetable"] for block in blocks),
            "process_ms": float(elapsed_ms),
            "detail": detail,
        }
        self.status_publisher.publish(String(data=json.dumps(
            strict_json_value(status),
            separators=(",", ":"),
            allow_nan=False,
        )))

    def stone_diagnostics(self, result):
        """Return convergence fields shared by block and status JSON."""
        def finite_or_none(value):
            value = float(value)
            return value if math.isfinite(value) else None

        if result is None:
            return {
                "state": STONE_LOST,
                "direct_observation_accepted": False,
                "fixed_frame": self.stone_fixed_frame,
                "measurement_width_m": None,
                "measurement_height_m": None,
                "measurement_shape_support": None,
                "measurement_point_count": 0,
                "measurement_source": None,
            }
        measurement = result.observation
        measurement_width = (
            None if measurement is None
            else finite_or_none(getattr(measurement, "width", math.nan))
        )
        measurement_height = (
            None if measurement is None
            else finite_or_none(getattr(measurement, "height", math.nan))
        )
        measurement_support = (
            None if measurement is None
            else finite_or_none(
                getattr(measurement, "shape_support", math.nan)
            )
        )
        fixed_pose = (
            None if result.fixed_transform is None
            else {
                "position_m": result.fixed_transform[:3, 3].tolist(),
                "rotation_fixed_from_stone": (
                    result.fixed_transform[:3, :3].tolist()
                ),
            }
        )
        return {
            "state": result.state,
            "locked": bool(result.locked),
            "direct_observation_accepted": bool(
                result.observation_accepted
            ),
            "source": result.source,
            "fixed_frame": self.stone_fixed_frame,
            "tf_mode": self.last_tf_mode,
            "relative_motion_available": bool(
                result.relative_motion_available
            ),
            "accepted_observations": int(result.accepted_observations),
            "rejected_observations": int(result.rejected_observations),
            "effective_observations": float(
                result.effective_observations
            ),
            "innovation_m": finite_or_none(result.innovation_m),
            "stable_observations": int(result.stable_observations),
            "relocalization_pending": bool(
                result.relocalization_pending
            ),
            "relocalization_anchor_observations": int(
                result.relocalization_anchor_observations
            ),
            "uncertainty_m": finite_or_none(result.uncertainty_m),
            "yaw_uncertainty_deg": finite_or_none(
                result.yaw_uncertainty_deg
            ),
            "age_seconds": finite_or_none(result.age_seconds),
            "measurement_width_m": measurement_width,
            "measurement_height_m": measurement_height,
            "measurement_shape_support": measurement_support,
            "measurement_point_count": (
                0 if measurement is None
                else int(getattr(measurement, "point_count", 0))
            ),
            "measurement_source": (
                None if measurement is None
                else str(getattr(measurement, "source", ""))
            ),
            "measurement_absolute_anchor": (
                None if measurement is None
                else bool(self.stone_estimator._is_absolute_anchor(measurement))
            ),
            "measurement_horizontal_clipped": (
                None if measurement is None
                else bool(getattr(measurement, "horizontal_clipped", False))
            ),
            "fixed_pose": fixed_pose,
        }


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = None
    try:
        node = BlockStateLiveNode()
        # TF subscriptions use a re-entrant callback group.  A second worker
        # lets the time-matched transform arrive while RGB inference is active.
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
