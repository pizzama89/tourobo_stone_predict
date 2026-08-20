"""Block-independent stone-wall masking and short-term pose tracking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np


STONE_OBSERVED = "STONE_OBSERVED"
STONE_PREDICTED = "STONE_PREDICTED"
STONE_LOST = "STONE_LOST"
STONE_ACQUIRING = "STONE_ACQUIRING"
STONE_LOCKED = "STONE_LOCKED"


@dataclass
class ExclusionResult:
    """Disjoint pixel sets used by block and stone perception."""

    block_mask: np.ndarray
    exclusion_mask: np.ndarray
    depth_boundary_mask: np.ndarray
    depth_cluster_mask: np.ndarray
    valid_stone_mask: np.ndarray
    block_pixels: int
    excluded_pixels: int
    depth_boundary_pixels: int
    depth_cluster_pixels: int
    valid_stone_points: int


@dataclass
class StoneTrackResult:
    """Current stone pose plus state and uncertainty diagnostics."""

    transform: np.ndarray | None
    state: str
    confidence: float
    uncertainty_m: float
    age_seconds: float
    source: str
    observation: object | None
    relative_motion_available: bool


@dataclass
class TemporalStoneResult:
    """Pose produced by fixed-frame, multi-observation stone fusion."""

    transform: np.ndarray | None
    fixed_transform: np.ndarray | None
    state: str
    confidence: float
    uncertainty_m: float
    yaw_uncertainty_deg: float
    age_seconds: float
    source: str
    observation: object | None
    relative_motion_available: bool
    accepted_observations: int
    rejected_observations: int
    effective_observations: float
    innovation_m: float
    stable_observations: int
    observation_accepted: bool
    locked: bool
    relocalization_pending: bool
    relocalization_anchor_observations: int


@dataclass
class _FixedStoneObservation:
    """One accepted T_fixed_stone measurement and its information weight."""

    transform: np.ndarray
    stamp_seconds: float
    sigma_m: float
    quality: float
    novelty: float
    independence: float


def _odd_kernel(value):
    value = max(1, int(value))
    return value if value % 2 else value + 1


def _detection_mask(detection, shape):
    """Use an instance mask, retaining a conservative bbox fallback."""
    if getattr(detection, "mask", None) is not None:
        mask = np.asarray(detection.mask, dtype=bool)
        if mask.shape != shape:
            mask = cv2.resize(
                mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        return mask
    mask = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = np.rint(detection.bbox).astype(int)
    x1, x2 = np.clip((x1, x2), 0, shape[1])
    y1, y2 = np.clip((y1, y2), 0, shape[0])
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = True
    return mask


def depth_noise_sigma_m(range_m):
    """Conservative D435-class axial noise model used for cluster expansion."""
    range_m = np.asarray(range_m, dtype=np.float64)
    return 0.004 + 0.003 * np.square(np.maximum(range_m, 0.0))


def build_block_exclusion_mask(
    detections,
    depth,
    dilation_size=7,
    mode="depth_cluster",
):
    """
    Build stone-only validity without modifying block RGB-D inputs.

    ``mode`` is one of ``none``, ``mask``, ``dilate``, ``depth_edge`` or
    ``depth_cluster``.  The final mode includes dilation, discontinuity pixels
    and same-range pixels immediately outside each YOLO instance mask.
    """
    if mode not in {"none", "mask", "dilate", "depth_edge", "depth_cluster"}:
        raise ValueError(f"unknown exclusion mode: {mode}")
    depth = np.asarray(depth)
    block = np.zeros(depth.shape, dtype=bool)
    instance_masks = []
    for detection in detections:
        mask = _detection_mask(detection, depth.shape)
        if mask.any():
            block |= mask
            instance_masks.append(mask)

    kernel_size = _odd_kernel(dilation_size)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(block.astype(np.uint8), kernel, iterations=1).astype(bool)

    finite = np.isfinite(depth) & (depth >= 0.35) & (depth <= 6.0)
    safe_depth = np.where(finite, depth, 0.0).astype(np.float32)
    local_max = cv2.dilate(safe_depth, np.ones((3, 3), np.uint8))
    local_min_source = np.where(finite, depth, np.inf).astype(np.float32)
    local_min = cv2.erode(local_min_source, np.ones((3, 3), np.uint8))
    discontinuity = finite & np.isfinite(local_min) & (
        (local_max - local_min) > np.maximum(0.020, 3.0 * depth_noise_sigma_m(depth))
    )
    boundary_ring = cv2.dilate(
        dilated.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1
    ).astype(bool)
    boundary = discontinuity & boundary_ring

    cluster = np.zeros(depth.shape, dtype=bool)
    cluster_kernel = np.ones((kernel_size + 4, kernel_size + 4), np.uint8)
    for mask in instance_masks:
        samples = depth[mask & finite]
        if len(samples) < 8:
            continue
        centre = float(np.median(samples))
        deviation = float(np.median(np.abs(samples - centre)))
        tolerance = max(
            0.025,
            3.0 * float(depth_noise_sigma_m(centre)),
            3.5 * deviation,
        )
        neighbourhood = cv2.dilate(
            mask.astype(np.uint8), cluster_kernel, iterations=1
        ).astype(bool)
        cluster |= neighbourhood & finite & (np.abs(depth - centre) <= tolerance)

    if mode == "none":
        excluded = np.zeros(depth.shape, dtype=bool)
    elif mode == "mask":
        excluded = block
    elif mode == "dilate":
        excluded = dilated
    elif mode == "depth_edge":
        excluded = dilated | boundary
    else:
        excluded = dilated | boundary | cluster
    valid_stone = finite & ~excluded
    return ExclusionResult(
        block_mask=block,
        exclusion_mask=excluded,
        depth_boundary_mask=boundary & ~dilated,
        depth_cluster_mask=cluster & ~dilated,
        valid_stone_mask=valid_stone,
        block_pixels=int(block.sum()),
        excluded_pixels=int(excluded.sum()),
        depth_boundary_pixels=int((boundary & ~dilated).sum()),
        depth_cluster_pixels=int((cluster & ~dilated).sum()),
        valid_stone_points=int(valid_stone.sum()),
    )


def rotation_angle(rotation):
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.acos(cosine))


def observed_uncertainty(localization, exclusion_ratio=0.0):
    """Derive a metric boundary margin from actual fit diagnostics."""
    residual = max(0.0, float(localization.residual))
    support = float(np.clip(localization.shape_support, 0.0, 1.0))
    points = max(0, int(localization.point_count))
    point_penalty = 0.030 / math.sqrt(max(1.0, points / 60.0))
    support_penalty = 0.025 * (1.0 - support)
    exclusion_penalty = 0.020 * float(np.clip(exclusion_ratio, 0.0, 1.0))
    return float(np.clip(
        0.006 + 2.0 * residual + point_penalty + support_penalty
        + exclusion_penalty,
        0.012,
        0.120,
    ))


def _quarter_turn(index):
    angle = int(index) * math.pi / 2.0
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.array([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _align_square_rotation(rotation, reference):
    """Choose the 90-degree-equivalent square orientation nearest reference."""
    rotation = np.asarray(rotation, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    options = [rotation @ _quarter_turn(index) for index in range(4)]
    return min(
        options,
        key=lambda option: rotation_angle(reference.T @ option),
    )


def _weighted_rotation_mean(rotations, weights, reference):
    aligned = [
        _align_square_rotation(rotation, reference) for rotation in rotations
    ]
    matrix = sum(
        float(weight) * rotation
        for weight, rotation in zip(weights, aligned)
    )
    left, _, right = np.linalg.svd(matrix)
    result = left @ right
    if np.linalg.det(result) < 0.0:
        left[:, -1] *= -1.0
        result = left @ right
    return result, aligned


class TemporalStoneEstimator:
    """Robustly fuse a static stone pose in an odom/map-like fixed frame.

    Each RGB-D observation is first transformed into the fixed frame.  A
    bounded history, Huber weighting, square-yaw canonicalization and a
    physical uncertainty floor keep the result stable without claiming false
    certainty from many correlated video frames.  The result is transformed
    back into the current camera frame for the existing block-state pipeline.
    """

    def __init__(
        self,
        hold_seconds=2.0,
        lost_uncertainty_m=0.14,
        window_seconds=12.0,
        maximum_observations=48,
        minimum_lock_observations=4,
        minimum_effective_observations=2.2,
        minimum_stable_observations=3,
        lock_uncertainty_m=0.045,
        lock_innovation_m=0.035,
        lock_yaw_uncertainty_deg=4.5,
        translation_gate_m=0.18,
        rotation_gate_deg=18.0,
        uncertainty_floor_m=0.015,
        yaw_uncertainty_floor_deg=1.5,
        reinitialize_seconds=8.0,
        relocalization_translation_gate_m=0.075,
        relocalization_rotation_gate_deg=12.0,
        minimum_relocalization_anchor_observations=2,
    ):
        self.hold_seconds = float(hold_seconds)
        self.lost_uncertainty_m = float(lost_uncertainty_m)
        self.window_seconds = float(window_seconds)
        self.maximum_observations = max(1, int(maximum_observations))
        self.minimum_lock_observations = max(
            1, int(minimum_lock_observations)
        )
        self.minimum_effective_observations = float(
            minimum_effective_observations
        )
        self.minimum_stable_observations = max(
            1, int(minimum_stable_observations)
        )
        self.lock_uncertainty_m = float(lock_uncertainty_m)
        self.lock_innovation_m = float(lock_innovation_m)
        self.lock_yaw_uncertainty_deg = float(lock_yaw_uncertainty_deg)
        self.translation_gate_m = float(translation_gate_m)
        self.rotation_gate_rad = math.radians(float(rotation_gate_deg))
        self.uncertainty_floor_m = float(uncertainty_floor_m)
        self.yaw_uncertainty_floor_deg = float(
            yaw_uncertainty_floor_deg
        )
        self.reinitialize_seconds = float(reinitialize_seconds)
        self.relocalization_translation_gate_m = float(
            relocalization_translation_gate_m
        )
        self.relocalization_rotation_gate_rad = math.radians(
            float(relocalization_rotation_gate_deg)
        )
        self.minimum_relocalization_anchor_observations = max(
            1, int(minimum_relocalization_anchor_observations)
        )
        self.observations = deque(maxlen=self.maximum_observations)
        self.reset()

    def reset(self):
        """Forget the fixed-frame hypothesis and all convergence evidence."""
        self.observations.clear()
        self.fixed_transform = None
        self.last_output_transform = None
        self.last_observation = None
        self.last_observed_stamp = None
        self.last_stamp = None
        self.last_camera_pose = None
        self.last_information_camera_pose = None
        self.last_information_stamp = None
        self.uncertainty_m = math.inf
        self.yaw_uncertainty_deg = math.inf
        self.confidence = 0.0
        self.effective_observations = 0.0
        self.innovation_m = math.inf
        self.stable_observations = 0
        self.accepted_observations = 0
        self.rejected_observations = 0
        self.has_locked = False
        self.relocalization_pending = False
        self.relocalization_anchor_observations = 0
        self.relocalization_epoch_seeded = False

    def preview(self, camera_pose, stamp_seconds=None):
        """Return the retained fused prior, even after public state becomes LOST.

        ``LOST`` disables downstream targeting; it must not erase the last
        well-converged pose of a physically fixed landmark.  Keeping this prior
        also prevents an oblique partial face from becoming a new cold-start
        origin when the landmark comes back into view.
        """
        if self.fixed_transform is None:
            return None
        if camera_pose is None:
            return (
                None if self.last_output_transform is None
                else self.last_output_transform.copy()
            )
        camera_pose = np.asarray(camera_pose, dtype=np.float64)
        return np.linalg.inv(camera_pose) @ self.fixed_transform

    @staticmethod
    def _is_absolute_anchor(observation):
        """Whether an observation independently constrains the box centre.

        New localizers publish ``absolute_anchor`` explicitly.  The source
        fallback keeps older recordings and tests compatible while ensuring a
        prior/partial fit can validate a retained pose but cannot recursively
        manufacture new absolute information.
        """
        explicit = getattr(observation, "absolute_anchor", None)
        if explicit is not None:
            return bool(explicit)
        source = str(getattr(observation, "source", ""))
        return "PRIOR" not in source and "PARTIAL" not in source

    @staticmethod
    def _measurement_quality(observation):
        confidence = float(np.clip(observation.confidence, 0.05, 1.0))
        support = float(np.clip(observation.shape_support, 0.0, 1.0))
        points = max(0, int(observation.point_count))
        point_quality = float(np.clip(math.sqrt(points / 300.0), 0.25, 1.0))
        quality = confidence * (0.35 + 0.65 * support) * point_quality
        source = str(getattr(observation, "source", ""))
        # A prior fit inherits its poorly observable tangent coordinate from
        # this estimator.  It may maintain a lock, but must not independently
        # create strong convergence evidence by feeding the prior back.
        if "PRIOR" in source:
            quality *= 0.35
        elif "PARTIAL" in source or support < 0.45:
            quality *= 0.55
        return float(np.clip(quality, 0.03, 1.0))

    @staticmethod
    def _measurement_independence(observation):
        """Discount coordinates inherited from a previous prior forever."""
        source = str(getattr(observation, "source", ""))
        if "PRIOR" in source:
            return 0.30
        if "PARTIAL" in source or float(observation.shape_support) < 0.45:
            return 0.55
        return 1.0

    def _viewpoint_novelty(self, stamp_seconds, camera_pose):
        if (
            self.last_information_stamp is None
            or self.last_information_camera_pose is None
        ):
            return 1.0
        elapsed = max(0.0, stamp_seconds - self.last_information_stamp)
        relative = (
            np.linalg.inv(self.last_information_camera_pose) @ camera_pose
        )
        translation = float(np.linalg.norm(relative[:3, 3]))
        angle = rotation_angle(relative[:3, :3])
        return float(np.clip(max(
            0.18,
            elapsed / 1.0,
            translation / 0.08,
            angle / math.radians(8.0),
        ), 0.18, 1.0))

    def _prune(self, stamp_seconds):
        while (
            self.observations
            and stamp_seconds - self.observations[0].stamp_seconds
            > self.window_seconds
        ):
            self.observations.popleft()

    def _begin_relocalization_epoch(self, stamp_seconds):
        """Seed a new active window from the retained, converged landmark.

        Old video frames may be outside ``window_seconds`` after a long
        occlusion.  A synthetic memory record keeps the previously converged
        landmark in the robust mean, without counting it as a fresh camera
        observation or advancing the relocalization confirmation counter.
        """
        if self.fixed_transform is None:
            return
        retained = self.fixed_transform.copy()
        retained_sigma = float(np.clip(
            self.uncertainty_m,
            self.uncertainty_floor_m,
            max(self.uncertainty_floor_m, self.relocalization_translation_gate_m),
        ))
        self.observations.clear()
        self.observations.append(_FixedStoneObservation(
            retained,
            float(stamp_seconds),
            retained_sigma,
            max(0.65, float(self.confidence)),
            1.0,
            1.0,
        ))
        self.relocalization_pending = True
        self.relocalization_anchor_observations = 0
        self.relocalization_epoch_seeded = True
        self.stable_observations = 0

    def _recompute(self):
        records = list(self.observations)
        if not records:
            self.fixed_transform = None
            self.uncertainty_m = math.inf
            self.yaw_uncertainty_deg = math.inf
            self.effective_observations = 0.0
            return

        positions = np.asarray([
            record.transform[:3, 3] for record in records
        ], dtype=np.float64)
        base_weights = np.asarray([
            record.quality * record.novelty / max(record.sigma_m, 0.008) ** 2
            for record in records
        ], dtype=np.float64)
        centre = np.median(positions, axis=0)
        robust_weights = base_weights.copy()
        for _ in range(4):
            distances = np.linalg.norm(positions - centre, axis=1)
            median_distance = float(np.median(distances))
            huber_limit = max(0.025, 2.5 * median_distance)
            huber = np.ones_like(distances)
            outside = distances > huber_limit
            huber[outside] = huber_limit / np.maximum(
                distances[outside], 1e-9
            )
            robust_weights = base_weights * huber
            centre = np.average(positions, axis=0, weights=robust_weights)

        reference = (
            records[-1].transform[:3, :3]
            if self.fixed_transform is None
            else self.fixed_transform[:3, :3]
        )
        rotation, aligned = _weighted_rotation_mean(
            [record.transform[:3, :3] for record in records],
            robust_weights,
            reference,
        )
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation
        transform[:3, 3] = centre
        self.fixed_transform = transform

        normalized = robust_weights / max(float(robust_weights.max()), 1e-12)
        effective = float(
            np.square(normalized.sum())
            / max(float(np.square(normalized).sum()), 1e-12)
        )
        # Also account for view novelty and prior-derived observations.  This
        # prevents a stationary 4-Hz stream from becoming overconfident.
        evidence = float(sum(
            record.novelty * record.independence
            for record in records
        ))
        self.effective_observations = min(effective, evidence)
        information = float(sum(
            record.quality * record.novelty
            / max(record.sigma_m, 0.008) ** 2
            for record in records
        ))
        measurement_sigma = math.sqrt(1.0 / max(information, 1e-9))
        distances = np.linalg.norm(positions - centre, axis=1)
        scatter = min(0.12, 0.75 * float(np.median(distances)))
        self.uncertainty_m = max(
            self.uncertainty_floor_m,
            math.sqrt(
                measurement_sigma ** 2
                + scatter ** 2 / max(self.effective_observations, 1.0)
            ),
        )
        rotation_residuals = np.asarray([
            rotation_angle(rotation.T @ item) for item in aligned
        ])
        rotation_scatter_deg = math.degrees(
            float(np.median(rotation_residuals))
        )
        self.yaw_uncertainty_deg = max(
            self.yaw_uncertainty_floor_deg,
            math.sqrt(
                (6.0 / math.sqrt(max(self.effective_observations, 0.1))) ** 2
                + (rotation_scatter_deg
                   / math.sqrt(max(self.effective_observations, 1.0))) ** 2
            ),
        )
        mean_confidence = float(np.average(
            [record.quality for record in records],
            weights=[record.novelty for record in records],
        ))
        convergence = 1.0 - math.exp(-self.effective_observations / 2.0)
        self.confidence = float(np.clip(
            mean_confidence * (0.55 + 0.45 * convergence), 0.0, 1.0
        ))

    def _current_uncertainty(self, stamp_seconds, camera_pose):
        if self.last_observed_stamp is None:
            return math.inf
        age = max(0.0, stamp_seconds - self.last_observed_stamp)
        motion = 0.0
        angle = 0.0
        if camera_pose is not None and self.last_camera_pose is not None:
            relative = np.linalg.inv(self.last_camera_pose) @ camera_pose
            motion = float(np.linalg.norm(relative[:3, 3]))
            angle = rotation_angle(relative[:3, :3])
        missing_tf_penalty = 0.012 * age if camera_pose is None else 0.0
        return float(
            self.uncertainty_m
            + 0.012 * age
            + 0.025 * motion
            + 0.012 * angle
            + missing_tf_penalty
        )

    def _make_result(
        self,
        transform,
        state,
        uncertainty,
        age,
        source,
        observation,
        camera_pose,
        observation_accepted,
    ):
        confidence = self.confidence
        if state == STONE_PREDICTED:
            confidence *= math.exp(-age / max(self.hold_seconds, 0.1))
        return TemporalStoneResult(
            None if transform is None else transform.copy(),
            None if self.fixed_transform is None
            else self.fixed_transform.copy(),
            state,
            float(confidence),
            float(uncertainty),
            float(self.yaw_uncertainty_deg),
            float(age),
            source,
            observation,
            camera_pose is not None,
            int(self.accepted_observations),
            int(self.rejected_observations),
            float(self.effective_observations),
            float(self.innovation_m),
            int(self.stable_observations),
            bool(observation_accepted),
            bool(state in {STONE_LOCKED, STONE_PREDICTED}),
            bool(self.relocalization_pending),
            int(self.relocalization_anchor_observations),
        )

    def update(
        self,
        observation,
        stamp_seconds,
        camera_pose=None,
        exclusion_ratio=0.0,
    ):
        """Fuse one direct observation, or predict through a short dropout."""
        stamp_seconds = float(stamp_seconds)
        camera_pose = (
            None if camera_pose is None
            else np.asarray(camera_pose, dtype=np.float64)
        )
        if self.last_stamp is not None and stamp_seconds < self.last_stamp - 1e-6:
            self.reset()
        self.last_stamp = stamp_seconds

        if observation is not None and camera_pose is None:
            # A direct camera-frame result is useful for visualization, but it
            # cannot contribute to a moving-camera convergence claim.
            sigma = observed_uncertainty(observation, exclusion_ratio)
            self.last_output_transform = np.asarray(
                observation.transform, dtype=np.float64
            ).copy()
            self.last_observation = observation
            self.last_observed_stamp = stamp_seconds
            self.uncertainty_m = sigma
            self.yaw_uncertainty_deg = max(
                self.yaw_uncertainty_floor_deg, 8.0
            )
            self.confidence = float(observation.confidence)
            return self._make_result(
                self.last_output_transform,
                STONE_ACQUIRING,
                sigma,
                0.0,
                "DIRECT_WITHOUT_FIXED_FRAME",
                observation,
                camera_pose,
                True,
            )

        accepted = False
        absolute_anchor = False
        prolonged_relocalization = False
        source = "NO_STONE_OBSERVATION"
        if observation is not None:
            absolute_anchor = self._is_absolute_anchor(observation)
            prolonged_relocalization = bool(
                self.has_locked
                and self.last_observed_stamp is not None
                and stamp_seconds - self.last_observed_stamp
                > self.reinitialize_seconds
            )
            if prolonged_relocalization:
                # Retain the converged fixed-frame landmark.  The public state
                # remains non-locked until independent absolute observations
                # confirm it again.
                self.relocalization_pending = True
                self.relocalization_anchor_observations = 0
                self.relocalization_epoch_seeded = False
                self.stable_observations = 0
            measured = (
                camera_pose
                @ np.asarray(observation.transform, dtype=np.float64)
            )
            if self.fixed_transform is not None:
                measured[:3, :3] = _align_square_rotation(
                    measured[:3, :3], self.fixed_transform[:3, :3]
                )
                translation_error = float(np.linalg.norm(
                    measured[:3, 3] - self.fixed_transform[:3, 3]
                ))
                rotation_error = rotation_angle(
                    self.fixed_transform[:3, :3].T @ measured[:3, :3]
                )
                sigma = observed_uncertainty(observation, exclusion_ratio)
                position_gate = max(
                    self.translation_gate_m,
                    3.5 * (self.uncertainty_m + sigma),
                )
                angle_gate = self.rotation_gate_rad
                if not self.has_locked:
                    position_gate *= 1.6
                    angle_gate *= 1.6
                if prolonged_relocalization or self.relocalization_pending:
                    # A long-remembered fixed landmark is intentionally harder
                    # to replace than an acquiring hypothesis.  This rejects a
                    # plausible-looking but centre-biased oblique cold start.
                    position_gate = min(
                        position_gate,
                        self.relocalization_translation_gate_m,
                    )
                    angle_gate = min(
                        angle_gate,
                        self.relocalization_rotation_gate_rad,
                    )
                accepted = (
                    translation_error <= position_gate
                    and rotation_error <= angle_gate
                )
            else:
                sigma = observed_uncertainty(observation, exclusion_ratio)
                # A clipped/partial single face has no absolute tangent centre.
                # It can use an existing prior, but must never bootstrap one.
                accepted = absolute_anchor
                if not accepted:
                    source = "NON_ANCHOR_BOOTSTRAP_REJECTED"

            if accepted:
                novelty = self._viewpoint_novelty(stamp_seconds, camera_pose)
                quality = self._measurement_quality(observation)
                independence = self._measurement_independence(observation)
                if absolute_anchor:
                    if prolonged_relocalization or (
                        self.relocalization_pending
                        and not self.relocalization_epoch_seeded
                    ):
                        self._begin_relocalization_epoch(stamp_seconds)
                    self.observations.append(_FixedStoneObservation(
                        measured.copy(), stamp_seconds, sigma, quality, novelty,
                        independence,
                    ))
                    self._prune(stamp_seconds)
                    self._recompute()
                    self.innovation_m = float(np.linalg.norm(
                        measured[:3, 3] - self.fixed_transform[:3, 3]
                    ))
                    if self.innovation_m <= self.lock_innovation_m:
                        self.stable_observations += 1
                    else:
                        self.stable_observations = 0
                    self.accepted_observations += 1
                    self.last_information_camera_pose = camera_pose.copy()
                    self.last_information_stamp = stamp_seconds
                    if self.relocalization_pending:
                        self.relocalization_anchor_observations += 1
                        if (
                            self.relocalization_anchor_observations
                            >= self.minimum_relocalization_anchor_observations
                            and self.stable_observations
                            >= self.minimum_stable_observations
                        ):
                            self.relocalization_pending = False
                            self.relocalization_epoch_seeded = False
                    source = f"FUSED_{observation.source}"
                else:
                    # The current Depth supports the retained pose, but its weak
                    # tangent coordinate came from that same prior.  Refresh the
                    # observation age only; do not add it to the information
                    # history or allow it to complete relocalization.
                    self.innovation_m = float(translation_error)
                    source = f"VALIDATED_NON_ANCHOR_{observation.source}"
                self.last_observed_stamp = stamp_seconds
                self.last_camera_pose = camera_pose.copy()
                self.last_observation = observation
                if absolute_anchor and not self.relocalization_pending:
                    lock_ready = bool(
                        self.accepted_observations
                        >= self.minimum_lock_observations
                        and self.effective_observations
                        >= self.minimum_effective_observations
                        and self.stable_observations
                        >= self.minimum_stable_observations
                        and self.uncertainty_m <= self.lock_uncertainty_m
                        and self.yaw_uncertainty_deg
                        <= self.lock_yaw_uncertainty_deg
                    )
                    # LOCK describes the current fused window, not a permanent
                    # historical latch.  An accepted but high-innovation
                    # anchor must return the public frame to ACQUIRING until
                    # consecutive observations agree again.
                    self.has_locked = lock_ready
            else:
                self.rejected_observations += 1
                if self.fixed_transform is not None:
                    self.innovation_m = float(translation_error)
                self.stable_observations = 0
                if source == "NO_STONE_OBSERVATION":
                    source = (
                        "RELOCALIZATION_OUTLIER_REJECTED"
                        if prolonged_relocalization
                        or self.relocalization_pending
                        else "OUTLIER_REJECTED"
                    )

        transform = self.preview(camera_pose, stamp_seconds)
        if transform is not None:
            self.last_output_transform = transform.copy()
        age = (
            math.inf if self.last_observed_stamp is None
            else max(0.0, stamp_seconds - self.last_observed_stamp)
        )
        uncertainty = self._current_uncertainty(stamp_seconds, camera_pose)
        if transform is None:
            return self._make_result(
                None, STONE_LOST, uncertainty, age, source,
                observation, camera_pose, accepted,
            )
        if accepted:
            state = (
                STONE_LOCKED
                if self.has_locked and not self.relocalization_pending
                else STONE_ACQUIRING
            )
        elif self.relocalization_pending and age <= self.hold_seconds:
            state = STONE_ACQUIRING
        elif (
            self.has_locked
            and age <= self.hold_seconds
            and uncertainty <= self.lost_uncertainty_m
        ):
            state = STONE_PREDICTED
        elif not self.has_locked and age <= self.hold_seconds:
            state = STONE_ACQUIRING
        else:
            state = STONE_LOST
            transform = None
        return self._make_result(
            transform, state, uncertainty, age, source,
            observation, camera_pose, accepted,
        )


class StoneFrameTracker:
    """Track a fixed wall using consecutive camera motion, not global GT."""

    def __init__(self, hold_seconds=1.5, lost_uncertainty_m=0.12):
        self.hold_seconds = float(hold_seconds)
        self.lost_uncertainty_m = float(lost_uncertainty_m)
        self.transform = None
        self.last_camera_pose = None
        self.last_observed_stamp = None
        self.last_stamp = None
        self.base_uncertainty = math.inf
        self.confidence = 0.0

    def preview(self, camera_pose):
        """Predict T_camera_stone for localization initialization."""
        if self.transform is None:
            return None
        predicted = self.transform.copy()
        if camera_pose is not None and self.last_camera_pose is not None:
            predicted = (
                np.linalg.inv(np.asarray(camera_pose))
                @ np.asarray(self.last_camera_pose)
                @ predicted
            )
        return predicted

    def update(
        self,
        observation,
        stamp_seconds,
        camera_pose=None,
        exclusion_ratio=0.0,
    ):
        stamp_seconds = float(stamp_seconds)
        camera_pose = (
            None if camera_pose is None else np.asarray(camera_pose, dtype=np.float64)
        )
        if observation is not None:
            self.transform = np.asarray(observation.transform, dtype=np.float64).copy()
            self.last_observed_stamp = stamp_seconds
            self.last_stamp = stamp_seconds
            self.last_camera_pose = None if camera_pose is None else camera_pose.copy()
            self.base_uncertainty = observed_uncertainty(
                observation, exclusion_ratio
            )
            self.confidence = float(observation.confidence)
            return StoneTrackResult(
                self.transform.copy(), STONE_OBSERVED, self.confidence,
                self.base_uncertainty, 0.0, observation.source, observation,
                camera_pose is not None,
            )

        if self.transform is None or self.last_observed_stamp is None:
            return StoneTrackResult(
                None, STONE_LOST, 0.0, math.inf, math.inf,
                "NO_STONE_OBSERVATION", None, False,
            )

        translation = 0.0
        angle = 0.0
        relative_available = camera_pose is not None and self.last_camera_pose is not None
        if relative_available:
            relative = np.linalg.inv(camera_pose) @ self.last_camera_pose
            translation = float(np.linalg.norm(relative[:3, 3]))
            angle = rotation_angle(relative[:3, :3])
            self.transform = relative @ self.transform
            self.last_camera_pose = camera_pose.copy()
        self.last_stamp = stamp_seconds
        age = max(0.0, stamp_seconds - self.last_observed_stamp)
        uncertainty = (
            self.base_uncertainty
            + 0.018 * age
            + 0.035 * translation
            + 0.020 * angle
            + (0.010 * age if not relative_available else 0.0)
        )
        confidence = self.confidence * math.exp(-age / max(0.1, self.hold_seconds))
        if age > self.hold_seconds or uncertainty > self.lost_uncertainty_m:
            return StoneTrackResult(
                None, STONE_LOST, 0.0, uncertainty, age,
                "PREDICTION_EXPIRED", None, relative_available,
            )
        return StoneTrackResult(
            self.transform.copy(), STONE_PREDICTED, confidence, uncertainty,
            age, "RELATIVE_MOTION_PREDICTION" if relative_available
            else "STATIONARY_HOLD_PREDICTION", None, relative_available,
        )


def _deproject(depth, camera_matrix, mask, maximum_points=6000):
    matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    valid = (
        np.asarray(mask, dtype=bool)
        & np.isfinite(depth) & (depth >= 0.35) & (depth <= 6.0)
    )
    rows, columns = np.nonzero(valid)
    if len(rows) > maximum_points:
        indices = np.linspace(0, len(rows) - 1, maximum_points).astype(int)
        rows, columns = rows[indices], columns[indices]
    ranges = depth[rows, columns].astype(np.float64)
    return np.column_stack((
        (columns - matrix[0, 2]) * ranges / matrix[0, 0],
        (rows - matrix[1, 2]) * ranges / matrix[1, 1],
        ranges,
    ))


def debug_point_sets(depth, camera_matrix, exclusion, stone_transform=None):
    """Return separate block, accepted-stone and ignored camera-frame points."""
    block_points = _deproject(
        depth, camera_matrix, exclusion.block_mask
    )
    ignored_mask = exclusion.exclusion_mask & ~exclusion.block_mask
    ignored_points = _deproject(depth, camera_matrix, ignored_mask)
    if stone_transform is None:
        return block_points, np.empty((0, 3)), ignored_points
    candidate_points = _deproject(
        depth, camera_matrix, exclusion.valid_stone_mask, maximum_points=12000
    )
    transform = np.asarray(stone_transform, dtype=np.float64)
    local = (
        transform[:3, :3].T
        @ (candidate_points - transform[:3, 3]).T
    ).T
    inside = (
        (np.abs(local[:, 0]) <= 0.335)
        & (np.abs(local[:, 1]) <= 0.335)
        & (local[:, 2] >= -0.224)
        & (local[:, 2] <= 0.025)
    )
    distance = np.minimum.reduce((
        np.abs(np.abs(local[:, 0]) - 0.300),
        np.abs(np.abs(local[:, 1]) - 0.300),
        np.abs(local[:, 2]),
    ))
    stone_points = candidate_points[inside & (distance <= 0.018)]
    return block_points, stone_points, ignored_points
