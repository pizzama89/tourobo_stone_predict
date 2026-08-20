"""Regression tests for piecewise-static castle-block pose fusion."""

import math
from types import SimpleNamespace

import numpy as np

from torobo_block_perception.block_robustness import (
    BLOCK_ACQUIRING,
    BLOCK_LOCKED,
    BLOCK_LOST,
    BLOCK_MOVING,
    BLOCK_PREDICTED,
    TemporalBlockEstimator,
    align_cuboid_rotation,
    non_overlapping_candidate_indices,
    rotation_angle,
)


def transform(position, yaw=0.0):
    cosine, sine = math.cos(yaw), math.sin(yaw)
    result = np.eye(4)
    result[:3, :3] = np.array([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ])
    result[:3, 3] = position
    return result


def estimate(position, *, anchor=True, observable=(True, True, True), yaw=0.0):
    pose = transform(position, yaw)
    return SimpleNamespace(
        transform_camera=pose,
        transform_stone=pose,
        confidence=0.92,
        residual_m=0.004,
        point_count=700,
        observable_axes=observable,
        absolute_anchor=anchor,
    )


def converged_estimator(position=(0.0, 0.0, 0.25)):
    estimator = TemporalBlockEstimator(
        minimum_lock_observations=4,
        minimum_effective_observations=1.5,
        lock_uncertainty_m=0.060,
    )
    result = None
    offsets = [
        (0.025, -0.012, 0.008),
        (-0.018, 0.010, -0.006),
        (0.012, 0.005, 0.004),
        (-0.007, -0.004, -0.003),
        (0.004, 0.002, 0.001),
        (-0.003, 0.001, 0.000),
    ]
    for index, offset in enumerate(offsets):
        measured = np.asarray(position) + np.asarray(offset)
        result = estimator.update(
            estimate(measured), float(index), np.eye(4), np.eye(4),
            observation_purity=0.9, detection_confidence=0.9,
        )
    return estimator, result


def test_noisy_known_cuboids_converge_in_fixed_frame():
    truth = np.array([0.0, 0.0, 0.25])
    estimator, result = converged_estimator(truth)
    assert result.state == BLOCK_LOCKED
    assert result.locked
    assert np.linalg.norm(result.transform_fixed[:3, 3] - truth) < 0.010
    assert result.uncertainty_m < 0.060
    assert result.effective_observations >= 1.5
    assert estimator.accepted_observations == 6


def test_partial_face_cannot_bootstrap_and_does_not_move_prior_tangent():
    estimator = TemporalBlockEstimator()
    partial = estimate(
        [0.24, -0.18, 0.27], anchor=False,
        observable=(False, False, True),
    )
    cold = estimator.update(partial, 0.0, np.eye(4), np.eye(4))
    assert cold.state == BLOCK_LOST or cold.state == BLOCK_ACQUIRING
    assert cold.transform_fixed is None

    estimator, locked = converged_estimator()
    assert locked.state == BLOCK_LOCKED
    prior = locked.transform_fixed[:3, 3].copy()
    partial = estimate(
        [prior[0] + 0.30, prior[1] - 0.22, prior[2] + 0.006],
        anchor=False,
        observable=(False, False, True),
    )
    validated = estimator.update(
        partial, 7.0, np.eye(4), np.eye(4)
    )
    assert validated.state == BLOCK_LOCKED
    assert validated.observation_accepted
    assert not validated.observation_absolute_anchor
    np.testing.assert_allclose(
        validated.transform_fixed[:2, 3], prior[:2], atol=1e-9
    )


def test_one_large_outlier_does_not_replace_a_locked_pose():
    estimator, locked = converged_estimator()
    prior = locked.transform_fixed.copy()
    moving = estimator.update(
        estimate([0.31, 0.0, 0.25]), 7.0, np.eye(4), np.eye(4)
    )
    assert moving.state == BLOCK_MOVING
    assert not moving.observation_accepted
    np.testing.assert_allclose(estimator.fixed_transform, prior)
    recovered = estimator.update(
        estimate([0.002, -0.001, 0.25]), 7.25,
        np.eye(4), np.eye(4),
    )
    assert recovered.state == BLOCK_ACQUIRING
    assert recovered.motion_candidate_observations == 0
    assert np.linalg.norm(
        recovered.transform_fixed[:3, 3] - prior[:3, 3]
    ) < 0.010
    for index in range(2):
        recovered = estimator.update(
            estimate([0.002, -0.001, 0.25]),
            7.50 + 0.25 * index,
            np.eye(4),
            np.eye(4),
        )
    assert recovered.state == BLOCK_LOCKED


def test_consistent_motion_starts_a_new_epoch_and_relocks():
    estimator, result = converged_estimator()
    new_position = np.array([0.30, 0.04, 0.12])
    for index in range(3):
        result = estimator.update(
            estimate(new_position + [0.002 * index, 0.0, 0.0]),
            7.0 + 0.25 * index,
            np.eye(4), np.eye(4),
        )
    assert result.state == BLOCK_MOVING
    assert result.epoch == 1
    assert not result.locked

    for index in range(8):
        result = estimator.update(
            estimate(new_position + [(-1) ** index * 0.002, 0.001, 0.0]),
            8.0 + index,
            np.eye(4), np.eye(4),
        )
    assert result.state == BLOCK_LOCKED
    assert result.locked
    assert np.linalg.norm(
        result.transform_fixed[:3, 3] - new_position
    ) < 0.010


def test_near_square_quarter_turn_is_symmetry_but_long_axis_swap_is_not():
    reference = np.eye(3)
    quarter = transform([0.0, 0.0, 0.0], math.pi / 2)[:3, :3]
    aligned = align_cuboid_rotation(quarter, reference)
    assert rotation_angle(aligned) < 1e-8
    swap_long = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])
    aligned_long = align_cuboid_rotation(swap_long, reference)
    assert math.degrees(rotation_angle(aligned_long)) > 80.0


def test_prediction_expires_without_creating_a_targetable_lock():
    estimator, result = converged_estimator()
    predicted = estimator.update(None, 6.5, np.eye(4), np.eye(4))
    assert predicted.state == BLOCK_PREDICTED
    assert not predicted.observation_accepted
    lost = estimator.update(None, 12.0, np.eye(4), np.eye(4))
    assert lost.state == BLOCK_LOST
    assert lost.transform_fixed is None
    assert lost.transform_camera is None
    assert lost.transform_stone is None


def test_rotation_only_topple_enters_moving_and_starts_new_epoch():
    estimator, _ = converged_estimator()
    toppled = estimate([0.0, 0.0, 0.25])
    toppled.transform_camera[:3, :3] = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])
    toppled.transform_stone = toppled.transform_camera.copy()
    for index in range(3):
        result = estimator.update(
            toppled, 7.0 + 0.25 * index, np.eye(4), np.eye(4)
        )
        assert result.state == BLOCK_MOVING
        assert not result.locked
    assert result.epoch == 1


def test_slow_cumulative_drift_cannot_remain_locked_forever():
    estimator, _ = converged_estimator()
    states = []
    for index in range(1, 30):
        result = estimator.update(
            estimate([0.005 * index, 0.0, 0.25]),
            7.0 + 0.25 * index,
            np.eye(4),
            np.eye(4),
        )
        states.append(result.state)
        if result.epoch > 0:
            break
    assert BLOCK_MOVING in states
    assert result.epoch == 1
    assert not result.locked


def test_motion_state_survives_a_short_detection_dropout():
    estimator, _ = converged_estimator()
    moving = estimator.update(
        estimate([0.30, 0.0, 0.25]), 7.0, np.eye(4), np.eye(4)
    )
    assert moving.state == BLOCK_MOVING
    missed = estimator.update(None, 7.2, np.eye(4), np.eye(4))
    assert missed.state == BLOCK_MOVING
    assert not missed.observation_accepted


def test_expired_pose_is_not_returned_as_an_association_prior():
    estimator, _ = converged_estimator()
    current = estimator.preview(np.eye(4), np.eye(4), 6.5)
    assert current[0] is not None
    expired = estimator.preview(np.eye(4), np.eye(4), 12.0)
    assert expired == (None, None)


def test_low_depth_purity_cannot_create_absolute_information():
    estimator = TemporalBlockEstimator()
    for index in range(12):
        result = estimator.update(
            estimate([0.0, 0.0, 0.25]),
            float(index),
            np.eye(4),
            np.eye(4),
            observation_purity=0.15,
            detection_confidence=0.95,
        )
    assert not result.observation_absolute_anchor
    assert not result.locked
    assert result.transform_fixed is None


def test_low_quality_partial_cannot_refresh_a_stale_locked_track():
    estimator, locked = converged_estimator()
    fixed_before = locked.transform_fixed.copy()
    observed_before = estimator.last_observed_stamp
    bad_partial = estimate(
        fixed_before[:3, 3] + np.array([0.13, 0.0, 0.0]),
        anchor=False,
        observable=(True, False, False),
    )
    result = estimator.update(
        bad_partial,
        6.2,
        np.eye(4),
        np.eye(4),
        observation_purity=0.22,
        detection_confidence=0.95,
    )
    assert result.state == BLOCK_PREDICTED
    assert not result.observation_accepted
    assert not result.locked
    assert result.source == "LOW_QUALITY_BLOCK_OBSERVATION_REJECTED"
    assert estimator.last_observed_stamp == observed_before
    np.testing.assert_allclose(estimator.fixed_transform, fixed_before)


def test_rejected_high_quality_partial_is_publicly_prediction_only():
    estimator, locked = converged_estimator()
    fixed_before = locked.transform_fixed.copy()
    inconsistent = estimate(
        fixed_before[:3, 3] + np.array([0.132, 0.0, 0.0]),
        anchor=False,
        observable=(True, False, False),
    )
    rejected = estimator.update(
        inconsistent,
        6.2,
        np.eye(4),
        np.eye(4),
        observation_purity=0.9,
        detection_confidence=0.9,
    )
    assert rejected.state == BLOCK_PREDICTED
    assert not rejected.observation_accepted
    assert not rejected.locked
    np.testing.assert_allclose(estimator.fixed_transform, fixed_before)

    matching_partial = estimate(
        fixed_before[:3, 3],
        anchor=False,
        observable=(True, False, False),
    )
    validation = estimator.update(
        matching_partial,
        6.3,
        np.eye(4),
        np.eye(4),
        observation_purity=0.9,
        detection_confidence=0.9,
    )
    assert validation.observation_accepted
    assert validation.state == BLOCK_PREDICTED
    assert not validation.locked

    recovered = None
    for index in range(3):
        recovered = estimator.update(
            estimate(fixed_before[:3, 3]),
            6.5 + 0.2 * index,
            np.eye(4),
            np.eye(4),
            observation_purity=0.9,
            detection_confidence=0.9,
        )
    assert recovered.state == BLOCK_LOCKED
    assert recovered.observation_accepted
    assert recovered.locked


def test_long_gap_reacquisition_does_not_compare_with_the_old_lock_epoch():
    estimator, _ = converged_estimator()
    moved = estimate([0.30, 0.0, 0.25])
    first = estimator.update(moved, 11.0, np.eye(4), np.eye(4))
    second = estimator.update(moved, 11.25, np.eye(4), np.eye(4))
    assert first.state == BLOCK_ACQUIRING
    assert second.state == BLOCK_ACQUIRING
    assert second.source == "FUSED_BLOCK_ANCHOR"
    assert second.motion_candidate_observations == 0
    assert estimator.lock_epoch_transform is None


def test_overlapping_duplicate_keeps_one_physical_hypothesis_across_classes():
    positions = np.array([
        [0.0, 0.0, 0.15],
        [0.03, 0.01, 0.02],
        [0.0, 0.0, 0.44],
        [0.02, 0.01, 0.03],
    ])
    kept = non_overlapping_candidate_indices(
        positions,
        class_ids=[0, 0, 0, 1],
        scores=[0.95, 0.70, 0.90, 0.60],
    )
    # Candidates 1 and 3 overlap the stronger candidate 0.  A colour-class
    # disagreement does not make two intersecting solid blocks possible.
    # Candidate 2 is the next real 292 mm stack layer and must remain.
    assert kept == [0, 2]


def test_lock_is_removed_when_current_rotation_uncertainty_exceeds_limit():
    estimator, result = converged_estimator()
    assert result.state == BLOCK_LOCKED
    for stamp, roll in ((9.9, 30.0), (14.8, 0.0), (19.7, 30.0), (24.6, 0.0)):
        current = estimate([0.0, 0.0, 0.25])
        angle = math.radians(roll)
        current.transform_camera[:3, :3] = np.array([
            [1.0, 0.0, 0.0],
            [0.0, math.cos(angle), -math.sin(angle)],
            [0.0, math.sin(angle), math.cos(angle)],
        ])
        current.transform_stone = current.transform_camera.copy()
        result = estimator.update(
            current, stamp, np.eye(4), np.eye(4),
            observation_purity=0.9, detection_confidence=0.9,
        )
    assert result.rotation_uncertainty_deg > 12.0
    assert result.state == BLOCK_ACQUIRING
    assert not result.locked


def test_slow_cumulative_rotation_enters_a_new_motion_epoch():
    estimator, _ = converged_estimator()
    states = []
    for index in range(1, 60):
        angle = math.radians(index)
        current = estimate([0.0, 0.0, 0.25])
        current.transform_camera[:3, :3] = np.array([
            [1.0, 0.0, 0.0],
            [0.0, math.cos(angle), -math.sin(angle)],
            [0.0, math.sin(angle), math.cos(angle)],
        ])
        current.transform_stone = current.transform_camera.copy()
        result = estimator.update(
            current, 6.0 + 0.20 * index, np.eye(4), np.eye(4)
        )
        states.append(result.state)
        if result.epoch > 0:
            break
    assert BLOCK_MOVING in states
    assert result.epoch == 1
    assert not result.locked


def test_rotation_between_acceptance_and_motion_gates_is_not_a_deadband():
    estimator, _ = converged_estimator()
    angle = math.radians(33.0)
    moved = estimate([0.0, 0.0, 0.25])
    moved.transform_camera[:3, :3] = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(angle), -math.sin(angle)],
        [0.0, math.sin(angle), math.cos(angle)],
    ])
    moved.transform_stone = moved.transform_camera.copy()
    for index in range(3):
        result = estimator.update(
            moved, 6.2 + 0.20 * index, np.eye(4), np.eye(4)
        )
        assert result.state == BLOCK_MOVING
    assert result.epoch == 1


def test_partial_validation_does_not_cancel_motion_candidates():
    estimator, locked = converged_estimator()
    prior = locked.transform_fixed[:3, 3]
    moved = estimate(prior + np.array([0.30, 0.0, 0.0]))
    partial = estimate(
        prior,
        anchor=False,
        observable=(False, False, True),
    )
    result = None
    for index in range(3):
        result = estimator.update(
            moved, 6.2 + 0.40 * index, np.eye(4), np.eye(4)
        )
        if result.epoch > 0:
            break
        result = estimator.update(
            partial, 6.4 + 0.40 * index, np.eye(4), np.eye(4)
        )
        assert result.state == BLOCK_MOVING
        assert result.motion_candidate_observations == index + 1
    assert result.epoch == 1


def test_observable_axes_follow_the_applied_near_square_symmetry():
    estimator, locked = converged_estimator()
    measured = transform([0.10, 0.20, 0.25], math.pi / 2.0)
    partial = estimate(
        measured[:3, 3],
        anchor=False,
        observable=(True, False, False),
        yaw=math.pi / 2.0,
    )
    constrained, observable = estimator._constrain_unobservable_axes(
        measured, partial, False
    )
    assert tuple(observable) == (False, True, False)
    assert abs(constrained[0, 3] - locked.transform_fixed[0, 3]) < 1e-9
    assert abs(constrained[1, 3] - 0.20) < 1e-9
