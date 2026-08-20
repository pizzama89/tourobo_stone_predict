"""Temporal known-cuboid fusion for movable castle blocks.

Unlike the stone wall, a block is only piecewise static: it may be knocked
off the wall and settle at a new pose.  This module therefore keeps a robust
fixed-frame estimate while observations agree, rejects isolated pose jumps,
and starts a new convergence epoch only after several mutually consistent
motion observations.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import itertools
import math

import numpy as np

from .dataset import BLOCK_DIMS


BLOCK_ACQUIRING = "BLOCK_ACQUIRING"
BLOCK_LOCKED = "BLOCK_LOCKED"
BLOCK_MOVING = "BLOCK_MOVING"
BLOCK_PREDICTED = "BLOCK_PREDICTED"
BLOCK_LOST = "BLOCK_LOST"


@dataclass
class TemporalBlockResult:
    """Current fused block pose and convergence diagnostics."""

    transform_fixed: np.ndarray | None
    transform_camera: np.ndarray | None
    transform_stone: np.ndarray | None
    state: str
    confidence: float
    uncertainty_m: float
    rotation_uncertainty_deg: float
    age_seconds: float
    source: str
    observation: object | None
    accepted_observations: int
    rejected_observations: int
    effective_observations: float
    innovation_m: float
    stable_observations: int
    observation_accepted: bool
    observation_absolute_anchor: bool
    locked: bool
    motion_candidate_observations: int
    epoch: int


@dataclass
class _FixedBlockObservation:
    transform: np.ndarray
    stamp_seconds: float
    sigma_m: float
    quality: float
    novelty: float


def rotation_angle(rotation):
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.acos(cosine))


def _valid_transform(transform):
    try:
        matrix = np.asarray(transform, dtype=np.float64)
    except Exception:
        return False
    return bool(
        matrix.shape == (4, 4)
        and np.isfinite(matrix).all()
        and abs(float(np.linalg.det(matrix[:3, :3]))) > 1e-6
        and np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
    )


def cuboid_symmetries(dimensions=BLOCK_DIMS, axis_tolerance_m=0.010):
    """Return proper rotations indistinguishable for the known block.

    The two taped short sides differ by only 8.5 mm, below the tolerance used
    by the existing evaluator, while the 292 mm axis is never exchanged with
    a short side.
    """
    dimensions = np.asarray(dimensions, dtype=np.float64)
    result = []
    for permutation in itertools.permutations(range(3)):
        if np.max(
            np.abs(dimensions[list(permutation)] - dimensions)
        ) > axis_tolerance_m:
            continue
        basis = np.eye(3)[:, permutation]
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            symmetry = basis @ np.diag(signs)
            if np.linalg.det(symmetry) > 0.5:
                result.append(symmetry)
    return result


BLOCK_SYMMETRIES = cuboid_symmetries()


def non_overlapping_candidate_indices(
    positions, class_ids, scores, minimum_distance_m=0.19
):
    """Greedily retain one hypothesis for physically overlapping blocks.

    The smallest known block dimension is 210 mm.  Two centres closer than
    190 mm cannot represent two non-penetrating competition blocks, even when
    their orientations or predicted colour classes differ.  Keeping the
    stronger RGB-D / temporal hypothesis prevents one partially visible block
    from creating a second, shifted locked cuboid inside its neighbour.
    """
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    class_ids = np.asarray(class_ids).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not (len(positions) == len(class_ids) == len(scores)):
        raise ValueError("positions, class_ids and scores must have equal length")
    kept = []
    for index in sorted(
        range(len(positions)), key=lambda item: (-scores[item], item)
    ):
        if any(
            np.linalg.norm(positions[index] - positions[other])
            < float(minimum_distance_m)
            for other in kept
        ):
            continue
        kept.append(index)
    return sorted(kept)


def _align_cuboid_rotation_with_symmetry(rotation, reference):
    """Return the nearest equivalent orientation and applied symmetry."""
    rotation = np.asarray(rotation, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    return min(
        (
            (rotation @ symmetry, symmetry)
            for symmetry in BLOCK_SYMMETRIES
        ),
        key=lambda option: rotation_angle(reference.T @ option[0]),
    )


def align_cuboid_rotation(rotation, reference):
    """Choose the cuboid-equivalent orientation nearest ``reference``."""
    return _align_cuboid_rotation_with_symmetry(rotation, reference)[0]


def _weighted_rotation_mean(rotations, weights, reference):
    aligned = [
        align_cuboid_rotation(rotation, reference) for rotation in rotations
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


def _observable_axes(estimate):
    value = getattr(estimate, "observable_translation_axes", None)
    if value is None:
        value = getattr(estimate, "observable_axes", None)
    if value is None:
        return np.ones(3, dtype=bool)
    array = np.asarray(value, dtype=bool).reshape(-1)
    if len(array) != 3:
        return np.ones(3, dtype=bool)
    return array


def _absolute_anchor(estimate):
    explicit = getattr(estimate, "absolute_anchor", None)
    if explicit is not None:
        return bool(explicit)
    return bool(_observable_axes(estimate).all())


def observed_block_uncertainty(
    estimate, observation_purity=1.0, detection_confidence=1.0
):
    """Conservative metric sigma derived from the current RGB-D fit."""
    residual = max(0.0, float(getattr(estimate, "residual_m", 0.05)))
    points = max(0, int(getattr(estimate, "point_count", 0)))
    pose_confidence = float(np.clip(
        getattr(estimate, "confidence", 0.0), 0.0, 1.0
    ))
    purity = float(np.clip(observation_purity, 0.0, 1.0))
    detector = float(np.clip(detection_confidence, 0.0, 1.0))
    point_penalty = 0.030 / math.sqrt(max(1.0, points / 180.0))
    sigma = (
        0.008
        + 2.2 * residual
        + point_penalty
        + 0.020 * (1.0 - purity)
        + 0.018 * (1.0 - pose_confidence)
        + 0.012 * (1.0 - detector)
    )
    if not _absolute_anchor(estimate):
        sigma += 0.035
    return float(np.clip(sigma, 0.015, 0.160))


class TemporalBlockEstimator:
    """Fuse one piecewise-static block pose in an odom/map-like frame."""

    def __init__(
        self,
        hold_seconds=5.0,
        window_seconds=8.0,
        maximum_observations=32,
        minimum_lock_observations=4,
        minimum_effective_observations=1.7,
        minimum_stable_observations=3,
        lock_uncertainty_m=0.050,
        lock_innovation_m=0.050,
        lock_rotation_uncertainty_deg=12.0,
        translation_gate_m=0.105,
        rotation_gate_deg=32.0,
        uncertainty_floor_m=0.030,
        rotation_uncertainty_floor_deg=2.0,
        movement_gate_m=0.120,
        cumulative_movement_gate_m=0.080,
        rotation_movement_gate_deg=35.0,
        movement_rotation_consistency_deg=60.0,
        movement_consistency_gate_m=0.100,
        movement_confirmation_observations=3,
        settling_observations=3,
        minimum_anchor_purity=0.35,
        minimum_anchor_pose_confidence=0.30,
        maximum_anchor_residual_m=0.018,
        minimum_anchor_points=80,
    ):
        self.hold_seconds = float(hold_seconds)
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
        self.lock_rotation_uncertainty_deg = float(
            lock_rotation_uncertainty_deg
        )
        self.translation_gate_m = float(translation_gate_m)
        self.rotation_gate_rad = math.radians(float(rotation_gate_deg))
        self.uncertainty_floor_m = float(uncertainty_floor_m)
        self.rotation_uncertainty_floor_deg = float(
            rotation_uncertainty_floor_deg
        )
        self.movement_gate_m = float(movement_gate_m)
        self.cumulative_movement_gate_m = float(
            cumulative_movement_gate_m
        )
        self.rotation_movement_gate_rad = math.radians(
            float(rotation_movement_gate_deg)
        )
        self.movement_rotation_consistency_rad = math.radians(
            float(movement_rotation_consistency_deg)
        )
        self.movement_consistency_gate_m = float(
            movement_consistency_gate_m
        )
        self.movement_confirmation_observations = max(
            2, int(movement_confirmation_observations)
        )
        self.settling_observations = max(1, int(settling_observations))
        self.minimum_anchor_purity = float(minimum_anchor_purity)
        self.minimum_anchor_pose_confidence = float(
            minimum_anchor_pose_confidence
        )
        self.maximum_anchor_residual_m = float(maximum_anchor_residual_m)
        self.minimum_anchor_points = max(1, int(minimum_anchor_points))
        self.observations = deque(maxlen=self.maximum_observations)
        self.motion_candidates = deque(
            maxlen=self.movement_confirmation_observations
        )
        self.reset()

    def reset(self):
        self.observations.clear()
        self.motion_candidates.clear()
        self.fixed_transform = None
        self.last_observation = None
        self.last_observed_stamp = None
        self.last_stamp = None
        self.last_information_camera_pose = None
        self.last_information_stamp = None
        self.uncertainty_m = math.inf
        self.rotation_uncertainty_deg = math.inf
        self.confidence = 0.0
        self.effective_observations = 0.0
        self.innovation_m = math.inf
        self.stable_observations = 0
        self.settling_count = 0
        self.accepted_observations = 0
        self.rejected_observations = 0
        self.epoch_anchor_observations = 0
        self.has_locked = False
        self.motion_pending = False
        self.lock_epoch_transform = None
        self.epoch = 0

    def _prune(self, stamp_seconds):
        while (
            self.observations
            and stamp_seconds - self.observations[0].stamp_seconds
            > self.window_seconds
        ):
            self.observations.popleft()

    def _viewpoint_novelty(self, stamp_seconds, camera_pose):
        if (
            camera_pose is None
            or self.last_information_camera_pose is None
            or self.last_information_stamp is None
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

    @staticmethod
    def _measurement_quality(
        estimate, observation_purity, detection_confidence
    ):
        pose = float(np.clip(estimate.confidence, 0.05, 1.0))
        purity = float(np.clip(observation_purity, 0.05, 1.0))
        detector = float(np.clip(detection_confidence, 0.05, 1.0))
        points = max(0, int(estimate.point_count))
        point_quality = float(np.clip(
            math.sqrt(points / 400.0), 0.25, 1.0
        ))
        margin = float(getattr(estimate, "hypothesis_margin", math.nan))
        margin_quality = (
            1.0 if not math.isfinite(margin)
            else float(np.clip(0.35 + 4.0 * margin, 0.35, 1.0))
        )
        return float(np.clip(
            pose * purity * detector * point_quality * margin_quality,
            0.03,
            1.0,
        ))

    def _recompute(self):
        records = list(self.observations)
        if not records:
            self.fixed_transform = None
            self.uncertainty_m = math.inf
            self.rotation_uncertainty_deg = math.inf
            self.effective_observations = 0.0
            return
        positions = np.asarray([
            record.transform[:3, 3] for record in records
        ])
        base_weights = np.asarray([
            record.quality * record.novelty
            / max(record.sigma_m, 0.010) ** 2
            for record in records
        ])
        centre = np.median(positions, axis=0)
        robust_weights = base_weights.copy()
        for _ in range(4):
            distances = np.linalg.norm(positions - centre, axis=1)
            median = float(np.median(distances))
            huber_limit = max(0.025, 2.5 * median)
            huber = np.ones_like(distances)
            outside = distances > huber_limit
            huber[outside] = huber_limit / np.maximum(
                distances[outside], 1e-9
            )
            robust_weights = base_weights * huber
            centre = np.average(
                positions, axis=0, weights=robust_weights
            )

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
        fused = np.eye(4, dtype=np.float64)
        fused[:3, :3] = rotation
        fused[:3, 3] = centre
        self.fixed_transform = fused

        normalized = robust_weights / max(
            float(robust_weights.max()), 1e-12
        )
        statistical_effective = float(
            np.square(normalized.sum())
            / max(float(np.square(normalized).sum()), 1e-12)
        )
        novelty_evidence = float(sum(
            record.novelty for record in records
        ))
        self.effective_observations = min(
            statistical_effective, novelty_evidence
        )
        information = float(sum(
            record.quality * record.novelty
            / max(record.sigma_m, 0.010) ** 2
            for record in records
        ))
        measurement_sigma = math.sqrt(1.0 / max(information, 1e-9))
        distances = np.linalg.norm(positions - centre, axis=1)
        scatter = min(0.16, 0.75 * float(np.median(distances)))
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
        scatter_deg = math.degrees(float(np.median(rotation_residuals)))
        self.rotation_uncertainty_deg = max(
            self.rotation_uncertainty_floor_deg,
            math.sqrt(
                (8.0 / math.sqrt(max(self.effective_observations, 0.1))) ** 2
                + (scatter_deg
                   / math.sqrt(max(self.effective_observations, 1.0))) ** 2
            ),
        )
        mean_quality = float(np.average(
            [record.quality for record in records],
            weights=[record.novelty for record in records],
        ))
        convergence = 1.0 - math.exp(-self.effective_observations / 2.0)
        self.confidence = float(np.clip(
            mean_quality * (0.55 + 0.45 * convergence), 0.0, 1.0
        ))

    def _constrain_unobservable_axes(
        self, measured, estimate, absolute_anchor=None
    ):
        observable = _observable_axes(estimate)
        if self.fixed_transform is None:
            return measured, observable
        measured = measured.copy()
        aligned, symmetry = _align_cuboid_rotation_with_symmetry(
            measured[:3, :3], self.fixed_transform[:3, :3]
        )
        measured[:3, :3] = aligned
        # aligned = raw @ symmetry, so aligned local coordinates are
        # symmetry.T @ raw local coordinates.  Remap observability with the
        # same axis permutation before constraining the unobserved directions.
        observable = (
            np.abs(symmetry).T @ observable.astype(np.int8)
        ).astype(bool)
        local_delta = measured[:3, :3].T @ (
            self.fixed_transform[:3, 3] - measured[:3, 3]
        )
        for axis in np.nonzero(~observable)[0]:
            measured[:3, 3] += (
                measured[:3, :3][:, axis] * local_delta[axis]
            )
        if absolute_anchor is None:
            absolute_anchor = _absolute_anchor(estimate)
        if not absolute_anchor:
            # A one-face fit does not independently resolve the full
            # orientation.  Retain the previously converged cuboid axes while
            # still validating its observable face-normal position.
            measured[:3, :3] = self.fixed_transform[:3, :3]
        return measured, observable

    def preview(
        self,
        camera_pose=None,
        fixed_stone_transform=None,
        stamp_seconds=None,
    ):
        if (
            stamp_seconds is not None
            and self.last_observed_stamp is not None
            and float(stamp_seconds) - self.last_observed_stamp
            > self.hold_seconds
        ):
            return None, None
        if self.fixed_transform is None:
            return None, None
        camera = None
        stone = None
        if camera_pose is not None:
            camera = np.linalg.inv(camera_pose) @ self.fixed_transform
        if fixed_stone_transform is not None:
            stone = (
                np.linalg.inv(fixed_stone_transform) @ self.fixed_transform
            )
        return camera, stone

    def _make_result(
        self,
        state,
        stamp_seconds,
        camera_pose,
        fixed_stone_transform,
        source,
        observation,
        accepted,
        anchor,
        override_transform=None,
    ):
        fixed = None if state == BLOCK_LOST else self.fixed_transform
        if override_transform is not None:
            fixed = override_transform
        camera = (
            None if fixed is None or camera_pose is None
            else np.linalg.inv(camera_pose) @ fixed
        )
        stone = (
            None if fixed is None or fixed_stone_transform is None
            else np.linalg.inv(fixed_stone_transform) @ fixed
        )
        age = (
            math.inf if self.last_observed_stamp is None
            else max(0.0, stamp_seconds - self.last_observed_stamp)
        )
        uncertainty = self.uncertainty_m
        if math.isfinite(age):
            uncertainty += 0.012 * age
        if state == BLOCK_MOVING:
            uncertainty = max(uncertainty, self.innovation_m, 0.10)
        confidence = self.confidence
        if state == BLOCK_PREDICTED:
            confidence *= math.exp(-age / max(self.hold_seconds, 0.1))
        return TemporalBlockResult(
            None if fixed is None else fixed.copy(),
            None if camera is None else camera.copy(),
            None if stone is None else stone.copy(),
            state,
            float(confidence),
            float(uncertainty),
            float(self.rotation_uncertainty_deg),
            float(age),
            source,
            observation,
            int(self.accepted_observations),
            int(self.rejected_observations),
            float(self.effective_observations),
            float(self.innovation_m),
            int(self.stable_observations),
            bool(accepted),
            bool(anchor),
            bool(state == BLOCK_LOCKED),
            len(self.motion_candidates),
            int(self.epoch),
        )

    def _record_motion_candidate(self, record):
        if self.motion_candidates:
            previous = self.motion_candidates[-1]
            distance = float(np.linalg.norm(
                record.transform[:3, 3] - previous.transform[:3, 3]
            ))
            elapsed = record.stamp_seconds - previous.stamp_seconds
            aligned = align_cuboid_rotation(
                record.transform[:3, :3], previous.transform[:3, :3]
            )
            rotation = rotation_angle(
                previous.transform[:3, :3].T @ aligned
            )
            if (
                distance > self.movement_consistency_gate_m
                or rotation > self.movement_rotation_consistency_rad
                or elapsed > 0.8
            ):
                self.motion_candidates.clear()
        self.motion_candidates.append(record)

    def _start_motion_epoch(self):
        records = list(self.motion_candidates)
        self.observations.clear()
        self.observations.extend(records)
        self.motion_candidates.clear()
        self.epoch += 1
        self.has_locked = False
        self.motion_pending = True
        self.lock_epoch_transform = None
        self.settling_count = 0
        self.stable_observations = 0
        self.epoch_anchor_observations = len(records)
        self._recompute()

    def _lock_requirements_met(self):
        """Return whether the current fused epoch still satisfies LOCK."""
        return bool(
            not self.motion_pending
            and not self.motion_candidates
            and self.epoch_anchor_observations
            >= self.minimum_lock_observations
            and self.effective_observations
            >= self.minimum_effective_observations
            and self.stable_observations
            >= self.minimum_stable_observations
            and self.uncertainty_m <= self.lock_uncertainty_m
            and self.rotation_uncertainty_deg
            <= self.lock_rotation_uncertainty_deg
        )

    def update(
        self,
        estimate,
        stamp_seconds,
        camera_pose=None,
        fixed_stone_transform=None,
        observation_purity=1.0,
        detection_confidence=1.0,
    ):
        """Fuse a current block pose, or predict through a short dropout."""
        stamp_seconds = float(stamp_seconds)
        camera_pose = (
            None if camera_pose is None
            else np.asarray(camera_pose, dtype=np.float64)
        )
        fixed_stone_transform = (
            None if fixed_stone_transform is None
            else np.asarray(fixed_stone_transform, dtype=np.float64)
        )
        if camera_pose is not None and not _valid_transform(camera_pose):
            camera_pose = None
        if (
            fixed_stone_transform is not None
            and not _valid_transform(fixed_stone_transform)
        ):
            fixed_stone_transform = None
        if estimate is not None and not (
            _valid_transform(getattr(estimate, "transform_camera", None))
            and _valid_transform(getattr(estimate, "transform_stone", None))
        ):
            self.rejected_observations += 1
            estimate = None
        if self.last_stamp is not None and stamp_seconds < self.last_stamp - 1e-6:
            self.reset()
        self.last_stamp = stamp_seconds

        if estimate is None:
            if self.fixed_transform is None or self.last_observed_stamp is None:
                return self._make_result(
                    BLOCK_LOST, stamp_seconds, camera_pose,
                    fixed_stone_transform, "NO_BLOCK_OBSERVATION", None,
                    False, False,
                )
            age = stamp_seconds - self.last_observed_stamp
            state = (
                BLOCK_MOVING
                if (
                    (self.motion_pending or self.motion_candidates)
                    and age <= self.hold_seconds
                )
                else BLOCK_PREDICTED
                if self.has_locked and age <= self.hold_seconds
                else BLOCK_ACQUIRING
                if not self.has_locked and age <= min(1.0, self.hold_seconds)
                else BLOCK_LOST
            )
            return self._make_result(
                state, stamp_seconds, camera_pose, fixed_stone_transform,
                "FIXED_FRAME_PREDICTION" if state != BLOCK_LOST
                else "PREDICTION_EXPIRED",
                None, False, False,
                None if state != BLOCK_LOST else None,
            )

        quality_qualified = bool(
            float(observation_purity) >= self.minimum_anchor_purity
            and float(estimate.confidence)
            >= self.minimum_anchor_pose_confidence
            and float(estimate.residual_m)
            <= self.maximum_anchor_residual_m
            and int(estimate.point_count) >= self.minimum_anchor_points
        )
        anchor = bool(_absolute_anchor(estimate) and quality_qualified)
        self.last_observation = estimate
        if not quality_qualified:
            self.rejected_observations += 1
            age = (
                math.inf if self.last_observed_stamp is None
                else stamp_seconds - self.last_observed_stamp
            )
            state = (
                BLOCK_MOVING
                if (
                    (self.motion_pending or self.motion_candidates)
                    and age <= self.hold_seconds
                )
                else BLOCK_PREDICTED
                if self.has_locked and age <= self.hold_seconds
                else BLOCK_ACQUIRING
                if self.fixed_transform is not None
                and age <= min(1.0, self.hold_seconds)
                else BLOCK_LOST
            )
            return self._make_result(
                state,
                stamp_seconds,
                camera_pose,
                fixed_stone_transform,
                "LOW_QUALITY_BLOCK_OBSERVATION_REJECTED",
                estimate,
                False,
                False,
            )
        if camera_pose is None:
            # Do not claim temporal convergence from camera-frame poses while
            # the robot can move and no time-matched fixed transform exists.
            fixed = None
            if fixed_stone_transform is not None:
                fixed = fixed_stone_transform @ estimate.transform_stone
            return self._make_result(
                BLOCK_ACQUIRING, stamp_seconds, camera_pose,
                fixed_stone_transform, "DIRECT_WITHOUT_FIXED_FRAME",
                estimate, False, anchor, override_transform=fixed,
            )

        measured = camera_pose @ np.asarray(
            estimate.transform_camera, dtype=np.float64
        )
        measured, observable = self._constrain_unobservable_axes(
            measured, estimate, anchor
        )
        sigma = observed_block_uncertainty(
            estimate, observation_purity, detection_confidence
        )
        quality = self._measurement_quality(
            estimate, observation_purity, detection_confidence
        )
        novelty = self._viewpoint_novelty(stamp_seconds, camera_pose)
        record = _FixedBlockObservation(
            measured.copy(), stamp_seconds, sigma, quality, novelty
        )

        # A track retained beyond its public hold interval may have physically
        # moved while hidden.  Start a fresh epoch rather than forcing the new
        # observation through a stale static-landmark gate.
        prolonged = bool(
            self.fixed_transform is not None
            and self.last_observed_stamp is not None
            and stamp_seconds - self.last_observed_stamp > self.hold_seconds
        )
        if prolonged:
            self.observations.clear()
            self.motion_candidates.clear()
            self.fixed_transform = None
            self.has_locked = False
            self.motion_pending = False
            # The retained LOCK reference belongs to the object position
            # before the long visibility gap.  Keeping it would make the
            # second observation of a legitimate cold re-acquisition look
            # like a new movement candidate against the stale epoch.
            self.lock_epoch_transform = None
            self.epoch += 1
            self.epoch_anchor_observations = 0
            self.stable_observations = 0

        accepted = False
        source = "NON_ANCHOR_BOOTSTRAP_REJECTED"
        if self.fixed_transform is None:
            if anchor:
                accepted = True
                self.observations.append(record)
                self.epoch_anchor_observations = 1
                self._recompute()
                self.innovation_m = 0.0
                self.stable_observations = 1
                source = "BLOCK_ANCHOR_BOOTSTRAP"
        else:
            innovation_vector = measured[:3, 3] - self.fixed_transform[:3, 3]
            directions = measured[:3, :3][:, observable]
            observable_innovation = (
                directions.T @ innovation_vector
                if directions.size else np.empty(0)
            )
            translation_error = float(np.linalg.norm(observable_innovation))
            rotation_error = rotation_angle(
                self.fixed_transform[:3, :3].T @ measured[:3, :3]
            )
            self.innovation_m = translation_error
            position_gate = max(
                self.translation_gate_m,
                3.5 * (self.uncertainty_m + sigma),
            )
            if not self.has_locked:
                position_gate *= 1.45
            else:
                # Once converged, a broad uncertainty-derived gate must not
                # silently absorb an actual falling-block displacement.
                position_gate = min(position_gate, 0.160)
            if not anchor and self.lock_epoch_transform is not None:
                # A prior-constrained partial face can validate a converged
                # block but cannot justify a broad tangential reacquisition.
                # Keep its observable innovation within the normal LOCK gate.
                position_gate = min(
                    position_gate, self.lock_innovation_m
                )
            accepted = bool(
                translation_error <= position_gate
                and (not anchor or rotation_error <= self.rotation_gate_rad)
            )
            full_translation_error = float(np.linalg.norm(innovation_vector))
            epoch_displacement = (
                0.0
                if self.lock_epoch_transform is None
                else float(np.linalg.norm(
                    measured[:3, 3]
                    - self.lock_epoch_transform[:3, 3]
                ))
            )
            epoch_rotation_error = (
                0.0
                if self.lock_epoch_transform is None
                else rotation_angle(
                    self.lock_epoch_transform[:3, :3].T
                    @ align_cuboid_rotation(
                        measured[:3, :3],
                        self.lock_epoch_transform[:3, :3],
                    )
                )
            )
            movement_outlier = bool(
                anchor
                and self.lock_epoch_transform is not None
                and (
                    full_translation_error > max(
                        self.movement_gate_m, position_gate
                    )
                    or epoch_displacement
                    > self.cumulative_movement_gate_m
                    or rotation_error > min(
                        self.rotation_gate_rad,
                        self.rotation_movement_gate_rad,
                    )
                    or epoch_rotation_error
                    > self.rotation_movement_gate_rad
                )
            )
            if movement_outlier:
                accepted = False
                self._record_motion_candidate(record)
                self.rejected_observations += 1
                self.stable_observations = 0
                source = "BLOCK_MOTION_CANDIDATE"
                if len(self.motion_candidates) >= (
                    self.movement_confirmation_observations
                ):
                    self._start_motion_epoch()
                    self.accepted_observations += len(self.observations)
                    self.last_observed_stamp = stamp_seconds
                    self.last_information_camera_pose = camera_pose.copy()
                    self.last_information_stamp = stamp_seconds
                    return self._make_result(
                        BLOCK_MOVING, stamp_seconds, camera_pose,
                        fixed_stone_transform, "BLOCK_MOTION_CONFIRMED",
                        estimate, True, True,
                    )
                return self._make_result(
                    BLOCK_MOVING, stamp_seconds, camera_pose,
                    fixed_stone_transform, source, estimate, False, True,
                    override_transform=measured,
                )
            if accepted:
                if anchor:
                    self.motion_candidates.clear()
                    self.observations.append(record)
                    self._prune(stamp_seconds)
                    self._recompute()
                    self.epoch_anchor_observations += 1
                    # Use innovation against the pre-update estimate.  The
                    # post-update mean is pulled toward this same measurement
                    # and would make a drifting sequence appear artificially
                    # stable.
                    self.innovation_m = translation_error
                    if self.innovation_m <= self.lock_innovation_m:
                        self.stable_observations += 1
                    else:
                        self.stable_observations = 0
                    source = "FUSED_BLOCK_ANCHOR"
                else:
                    # The visible face agrees with the retained known box but
                    # its inherited tangential centre is not fresh information.
                    source = "VALIDATED_PARTIAL_BLOCK"
                self.last_observed_stamp = stamp_seconds
                if self.motion_pending:
                    if self.innovation_m <= self.lock_innovation_m:
                        self.settling_count += 1
                    else:
                        self.settling_count = 0
                    if self.settling_count >= self.settling_observations:
                        self.motion_pending = False
            else:
                self.rejected_observations += 1
                self.stable_observations = 0
                source = "BLOCK_OUTLIER_REJECTED"

        if accepted:
            self.accepted_observations += 1
            self.last_observed_stamp = stamp_seconds
            if anchor:
                self.last_information_camera_pose = camera_pose.copy()
                self.last_information_stamp = stamp_seconds
            if self._lock_requirements_met():
                if not self.has_locked:
                    self.lock_epoch_transform = self.fixed_transform.copy()
                self.has_locked = True
            elif anchor:
                # LOCK is a current quality state, not a permanent latch.  A
                # newly accepted anchor can increase rotational scatter or
                # innovation; suppress targeting until the window converges
                # again instead of continuing to advertise the old lock.
                self.has_locked = False

        state = (
            BLOCK_MOVING if (self.motion_pending or self.motion_candidates)
            else BLOCK_LOCKED
            if (
                self.has_locked
                and accepted
                and self._lock_requirements_met()
            )
            # Keep the retained fixed-frame prior internally, but do not draw
            # a rejected current association as a fresh green LOCK.  This is
            # especially important when a partial face was assigned to the
            # wrong stacked block: it remains prediction-only and can never
            # become a target on that frame.
            else BLOCK_PREDICTED if self.has_locked
            else BLOCK_ACQUIRING
        )
        return self._make_result(
            state, stamp_seconds, camera_pose, fixed_stone_transform,
            source, estimate, accepted, anchor,
        )
