"""Known-block observability and prior-constraint regression tests."""

import math

import numpy as np

from torobo_block_perception.dataset import BLOCK_DIMS
from torobo_block_perception.geometry import (
    CUBOID_SYMMETRIES,
    PointObservation,
    _cuboid_observability,
    _rotation_angle,
    align_cuboid_rotation,
    estimate_pose,
)


def _face_grid(face_axis, face_sign, first_range, second_range, samples=20):
    half = BLOCK_DIMS / 2.0
    tangent_axes = [axis for axis in range(3) if axis != face_axis]
    first, second = np.meshgrid(
        np.linspace(*first_range, samples),
        np.linspace(*second_range, samples),
    )
    points = np.zeros((first.size, 3), dtype=np.float64)
    points[:, face_axis] = face_sign * half[face_axis]
    points[:, tangent_axes[0]] = first.ravel()
    points[:, tangent_axes[1]] = second.ravel()
    return points


def _observation(
    local_points, centre=(0.0, 0.0, 2.0), rotation=None
):
    if rotation is None:
        rotation = np.eye(3)
    points = (
        np.asarray(rotation, dtype=np.float64) @ local_points.T
    ).T + np.asarray(centre, dtype=np.float64)
    return PointObservation(
        points_camera=points,
        pixels=np.zeros((len(points), 2), dtype=np.int32),
        mask=np.ones((1, 1), dtype=bool),
        median_depth=float(np.median(points[:, 2])),
        purity=1.0,
        cluster_count=1,
        source="SYNTHETIC",
    )


def test_partial_single_face_observes_only_its_normal_axis():
    partial = _face_grid(2, -1, (-0.04, 0.04), (-0.04, 0.04))

    counts, spans, observable, absolute_anchor = _cuboid_observability(
        partial, np.ones(len(partial), dtype=bool)
    )

    assert counts == (0, 0, len(partial))
    np.testing.assert_allclose(spans, [0.08, 0.08, 0.0], atol=1e-12)
    assert observable == (False, False, True)
    assert not absolute_anchor


def test_full_face_is_anchor_but_two_small_faces_leave_one_free_axis():
    half = BLOCK_DIMS / 2.0
    full = _face_grid(
        2, -1, (-half[0], half[0]), (-half[1], half[1])
    )
    first_partial = _face_grid(2, -1, (-0.04, 0.04), (-0.04, 0.04))
    second_partial = _face_grid(0, 1, (-0.04, 0.04), (-0.04, 0.04))

    _, _, full_observable, full_anchor = _cuboid_observability(
        full, np.ones(len(full), dtype=bool)
    )
    counts, _, two_observable, two_anchor = _cuboid_observability(
        np.vstack((first_partial, second_partial)),
        np.ones(len(first_partial) + len(second_partial), dtype=bool),
    )

    assert full_observable == (True, True, True)
    assert full_anchor
    assert counts[0] >= 12 and counts[2] >= 12
    assert two_observable == (True, False, True)
    assert not two_anchor


def test_known_cuboid_full_face_publishes_observability_metadata():
    half = BLOCK_DIMS / 2.0
    full = _face_grid(
        2, -1, (-half[0], half[0]), (-half[1], half[1])
    )

    result = estimate_pose(
        _observation(full), np.eye(4), "known_cuboid_fit", seed=11
    )

    assert result is not None
    assert result.absolute_anchor
    assert result.observable_axes == (True, True, True)
    assert result.prior_constrained_axes == (False, False, False)
    assert result.visible_spans_m[0] >= 0.70 * BLOCK_DIMS[0]
    assert result.visible_spans_m[1] >= 0.70 * BLOCK_DIMS[1]


def test_known_cuboid_two_partial_faces_use_prior_for_free_axis():
    front = _face_grid(2, -1, (-0.08, 0.08), (-0.08, 0.08), samples=20)
    side = _face_grid(0, 1, (-0.08, 0.08), (-0.08, 0.08), samples=10)
    prior = np.eye(4)
    prior[:3, 3] = (0.01, -0.01, 2.02)

    result = estimate_pose(
        _observation(np.vstack((front, side))),
        np.eye(4),
        "known_cuboid_fit",
        seed=13,
        prior_transform_camera=prior,
    )

    assert result is not None
    assert result.face_support_counts[0] >= 12
    assert result.face_support_counts[2] >= 12
    assert result.observable_axes == (True, False, True)
    assert not result.absolute_anchor
    assert result.prior_constrained_axes == (False, True, False)
    np.testing.assert_allclose(
        result.transform_camera[:3, 3], [0.0, -0.01, 2.0], atol=0.004
    )


def test_partial_face_prior_preserves_tangents_but_updates_normal():
    partial = _face_grid(2, -1, (-0.04, 0.04), (-0.04, 0.04))
    prior = np.eye(4)
    prior[:3, 3] = (0.035, -0.025, 2.12)

    result = estimate_pose(
        _observation(partial),
        np.eye(4),
        "known_cuboid_fit",
        seed=7,
        prior_transform_camera=prior,
    )

    assert result is not None
    assert not result.absolute_anchor
    assert result.observable_axes == (False, False, True)
    assert result.prior_constrained_axes == (True, True, False)
    np.testing.assert_allclose(
        result.transform_camera[:2, 3], prior[:2, 3], atol=0.004
    )
    # The face plane plus the known 292 mm normal dimension overrides the
    # deliberately stale prior depth.
    assert np.isclose(result.transform_camera[2, 3], 2.0, atol=0.004)


def test_near_square_symmetry_is_aligned_without_swapping_long_axis():
    reference = np.eye(3)
    quarter_turn = next(
        symmetry
        for symmetry in CUBOID_SYMMETRIES
        if np.allclose(
            symmetry,
            np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        )
    )
    aligned, symmetry_index = align_cuboid_rotation(
        reference @ quarter_turn, reference
    )

    np.testing.assert_allclose(aligned, reference, atol=1e-12)
    assert 0 <= symmetry_index < len(CUBOID_SYMMETRIES)

    swaps_long_axis = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ])
    aligned_long, _ = align_cuboid_rotation(swaps_long_axis, reference)
    assert _rotation_angle(reference.T @ aligned_long) >= math.radians(89.0)


def test_known_cuboid_prior_keeps_equivalent_quarter_turn_continuous():
    half = BLOCK_DIMS / 2.0
    full = _face_grid(
        2, -1, (-half[0], half[0]), (-half[1], half[1])
    )
    quarter_turn = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    prior = np.eye(4)
    prior[:3, 3] = (0.0, 0.0, 2.0)

    result = estimate_pose(
        _observation(full, rotation=quarter_turn),
        np.eye(4),
        "known_cuboid_fit",
        seed=17,
        prior_transform_camera=prior,
    )

    assert result is not None and result.absolute_anchor
    assert _rotation_angle(
        prior[:3, :3].T @ result.transform_camera[:3, :3]
    ) < math.radians(0.1)
    assert 0 <= result.symmetry_index < len(CUBOID_SYMMETRIES)
