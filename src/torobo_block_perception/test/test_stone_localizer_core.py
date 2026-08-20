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

import cv2
import numpy as np

from torobo_block_perception.stone_localizer_core import (
    STONE_HEIGHT,
    StoneLocalization,
    _condition_prior_to_floor,
    _frame_edge_completion_shift,
    _lateral_search_mask,
    _matching_frame_edge_candidate,
    _pose_from_face,
    _refine_known_box,
    canonicalize_square_pose,
    color_candidate,
    color_candidates,
    localize_stone,
    project_points,
)
from torobo_block_perception import stone_localizer_core


def _vertical_face(x_low, x_high, samples=31):
    """Synthetic front-face points in an optical camera frame."""
    x_values, heights = np.meshgrid(
        np.linspace(x_low, x_high, samples),
        np.linspace(0.02, 0.18, 9),
    )
    return np.column_stack((
        x_values.ravel(),
        0.30 - heights.ravel(),
        np.full(x_values.size, 2.0),
    ))


def _synthetic_front_wall(front_range):
    """Render a metric front face and floor for range-limit tests."""
    height, width = 240, 320
    focal = 400.0
    centre_x, centre_y = 160.0, 100.0
    camera_matrix = np.array([
        [focal, 0.0, centre_x],
        [0.0, focal, centre_y],
        [0.0, 0.0, 1.0],
    ])
    image = np.full((height, width, 3), 220, dtype=np.uint8)
    depth = np.full((height, width), np.nan, dtype=np.float32)
    for row in range(int(centre_y) + 1, height):
        floor_range = 0.30 * focal / (row - centre_y)
        if 0.45 <= floor_range <= 6.0:
            depth[row, :] = floor_range

    half_width_px = 0.30 * focal / front_range
    top = centre_y + (0.30 - STONE_HEIGHT) * focal / front_range
    bottom = centre_y + 0.30 * focal / front_range
    x1 = int(np.ceil(centre_x - half_width_px))
    x2 = int(np.floor(centre_x + half_width_px))
    y1 = int(np.ceil(top))
    y2 = int(np.floor(bottom))
    cv2.rectangle(image, (x1, y1), (x2, y2), (95, 88, 73), -1)
    depth[y1:y2 + 1, x1:x2 + 1] = front_range
    return image, depth, camera_matrix


def _synthetic_far_image_edge_wall():
    """Render a partly cropped wall whose centre is beyond lateral 1.5 m."""
    height, width = 480, 640
    focal = 465.0
    centre_x, centre_y = 320.0, 240.0
    camera_height = 0.60
    front_range = 3.0
    wall_x = -1.90
    camera_matrix = np.array([
        [focal, 0.0, centre_x],
        [0.0, focal, centre_y],
        [0.0, 0.0, 1.0],
    ])
    image = np.full((height, width, 3), 220, dtype=np.uint8)
    depth = np.full((height, width), np.nan, dtype=np.float32)
    for row in range(int(centre_y) + 1, height):
        floor_range = camera_height * focal / (row - centre_y)
        if 0.45 <= floor_range <= 6.0:
            depth[row, :] = floor_range

    left = centre_x + (wall_x - 0.30) * focal / front_range
    right = centre_x + (wall_x + 0.30) * focal / front_range
    top = centre_y + (camera_height - STONE_HEIGHT) * focal / front_range
    bottom = centre_y + camera_height * focal / front_range
    x1 = max(0, int(np.ceil(left)))
    x2 = min(width - 1, int(np.floor(right)))
    y1 = int(np.ceil(top))
    y2 = int(np.floor(bottom))
    cv2.rectangle(image, (x1, y1), (x2, y2), (95, 88, 73), -1)
    depth[y1:y2 + 1, x1:x2 + 1] = front_range
    return image, depth, camera_matrix, wall_x, front_range


def test_prior_is_reconditioned_by_current_floor_height_and_gravity():
    prior = np.eye(4)
    prior[:3, :3] = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.98, -0.20],
        [0.0, 0.20, 0.98],
    ])
    prior[:3, 3] = (0.15, 0.50, 1.80)
    up = np.array([0.0, -1.0, 0.0])
    conditioned = _condition_prior_to_floor(prior, up, 0.60)
    assert np.isclose(conditioned[:3, 3] @ up + 0.60, STONE_HEIGHT)
    assert np.allclose(conditioned[:3, 2], up)
    assert np.allclose(conditioned[:3, :3].T @ conditioned[:3, :3], np.eye(3))
    assert np.isclose(np.linalg.det(conditioned[:3, :3]), 1.0)
    assert np.isclose(conditioned[0, 3], prior[0, 3])
    assert np.isclose(conditioned[2, 3], prior[2, 3])


def test_frame_edge_completion_shift_uses_perspective_axis_direction():
    missing_half = (0.600 - 0.380) / 2.0
    assert np.isclose(
        _frame_edge_completion_shift(
            np.array([1.0, 0.0, 0.0]),
            np.array([0.2, 0.1, 2.0]),
            0.380,
            (420, 100, 640, 220),
            640,
        ),
        missing_half,
    )
    # Reversing the local stone axis reverses the signed local correction,
    # while stone_x * shift still moves toward screen-right.
    assert np.isclose(
        _frame_edge_completion_shift(
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.2, 0.1, 2.0]),
            0.380,
            (420, 100, 640, 220),
            640,
        ),
        -missing_half,
    )
    assert _frame_edge_completion_shift(
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.1, 2.0]),
        0.380,
        (100, 100, 500, 220),
        640,
    ) == 0.0


def test_partial_face_at_right_frame_edge_completes_known_width_center():
    face = _vertical_face(-0.30, 0.08)
    empty = np.zeros((480, 640), dtype=np.uint8)
    result = _pose_from_face(
        face,
        np.array([0.0, 0.0, -1.0]),
        np.array([0.0, -1.0, 0.0]),
        0.30,
        (460, 100, 640, 220),
        (empty, empty, 0.002),
        "TEST",
        allow_partial=True,
    )

    assert result is not None
    # Percentile trimming loses a few millimetres at the visible edge; the
    # known-width completion still removes the large fragment-midpoint bias.
    assert abs(result.transform[0, 3]) < 0.012
    assert result.frame_edge_completed
    assert result.horizontal_clipped
    assert result.absolute_anchor
    assert result.source.endswith("_FRAME_EDGE_COMPLETED")


def test_borrowed_frame_edge_hint_requires_matching_physical_boundary():
    face = _vertical_face(-0.30, 0.08)
    empty = np.zeros((480, 640), dtype=np.uint8)
    camera_matrix = np.array([
        [400.0, 0.0, 320.0],
        [0.0, 400.0, 240.0],
        [0.0, 0.0, 1.0],
    ])

    result = _pose_from_face(
        face,
        np.array([0.0, 0.0, -1.0]),
        np.array([0.0, -1.0, 0.0]),
        0.30,
        # This candidate touches the left image edge, but its visible right
        # boundary is more than 200 px from the fitted face's right edge.
        (0, 100, 100, 220),
        (empty, empty, 0.002),
        "BORROWED_HINT",
        allow_partial=True,
        camera_matrix=camera_matrix,
        require_boundary_completion=True,
    )

    assert result is not None
    assert not result.frame_edge_completed
    assert not result.absolute_anchor
    assert not result.source.endswith("_FRAME_EDGE_COMPLETED")


def test_borrowed_frame_edge_hint_can_anchor_after_boundary_verification():
    face = _vertical_face(-0.30, 0.08)
    empty = np.zeros((480, 640), dtype=np.uint8)
    camera_matrix = np.array([
        [400.0, 0.0, 320.0],
        [0.0, 400.0, 240.0],
        [0.0, 0.0, 1.0],
    ])

    result = _pose_from_face(
        face,
        np.array([0.0, 0.0, -1.0]),
        np.array([0.0, -1.0, 0.0]),
        0.30,
        # x=0.08 at z=2 projects to u=336, so this borrowed outer boundary
        # is independently corroborated by the fitted metric face.
        (0, 100, 336, 220),
        (empty, empty, 0.002),
        "BORROWED_HINT",
        allow_partial=True,
        camera_matrix=camera_matrix,
        require_boundary_completion=True,
    )

    assert result is not None
    assert result.frame_edge_completed
    assert result.absolute_anchor
    assert np.isclose(result.transform[0, 3], -0.22, atol=0.012)


def test_nearly_half_visible_edge_crop_is_still_an_absolute_anchor():
    face = _vertical_face(-0.30, -0.005)
    empty = np.zeros((480, 640), dtype=np.uint8)
    result = _pose_from_face(
        face,
        np.array([0.0, 0.0, -1.0]),
        np.array([0.0, -1.0, 0.0]),
        0.30,
        (509, 100, 640, 220),
        (empty, empty, 0.002),
        "TEST",
        allow_partial=True,
    )

    assert result is not None
    assert 0.27 <= result.width < 0.30
    assert result.frame_edge_completed
    assert result.absolute_anchor


def test_small_edge_sliver_is_completed_but_not_an_absolute_anchor():
    face = _vertical_face(-0.30, -0.06)
    empty = np.zeros((480, 640), dtype=np.uint8)
    result = _pose_from_face(
        face,
        np.array([0.0, 0.0, -1.0]),
        np.array([0.0, -1.0, 0.0]),
        0.30,
        (540, 100, 640, 220),
        (empty, empty, 0.002),
        "TEST",
        allow_partial=True,
    )

    assert result is not None
    assert result.frame_edge_completed
    assert not result.absolute_anchor


def test_known_box_refine_preserves_metric_frame_edge_completion(monkeypatch):
    """A tiny second-face sliver must not pull a completed centre sideways."""
    rng = np.random.default_rng(1)
    front_face = np.column_stack((
        rng.uniform(-0.27, 0.03, 900),
        np.full(900, -0.30),
        rng.uniform(0.02, 0.19, 900),
    ))
    side_sliver = np.column_stack((
        np.full(100, -0.27),
        rng.uniform(-0.30, 0.0, 100),
        rng.uniform(0.02, 0.19, 100),
    ))
    points = np.vstack((front_face, side_sliver))
    monkeypatch.setattr(
        stone_localizer_core,
        "_points",
        lambda *args, **kwargs: (
            points,
            np.zeros(len(points), dtype=int),
            np.zeros(len(points), dtype=int),
        ),
    )
    transform = np.eye(4)
    transform[:3, 3] = (0.0, 0.0, STONE_HEIGHT)
    empty = np.zeros((10, 10), dtype=np.uint8)
    result = StoneLocalization(
        transform=transform.copy(),
        confidence=0.9,
        width=0.295,
        height=0.18,
        residual=0.002,
        point_count=len(points),
        bbox=(5, 1, 10, 9),
        rgb_mask=empty,
        top_mask=empty,
        source="TEST_FRAME_EDGE_COMPLETED",
        absolute_anchor=True,
        horizontal_clipped=True,
        frame_edge_completed=True,
    )

    refined = _refine_known_box(
        np.ones((10, 10), dtype=np.float32),
        np.eye(3),
        np.array([0.0, 0.0, 1.0]),
        0.0,
        np.array([0.0, 1.0, 0.0]),
        result,
    )

    # Without the two-face observability guard this fixture moves +20 mm in x
    # even though the known-width crop already supplied the metric centre.
    np.testing.assert_allclose(refined.transform, transform, atol=1e-12)
    assert refined.shape_support >= 0.58
    assert refined.source.endswith("_KNOWN_BOX_VALIDATED")


def test_non_edge_partial_face_uses_prior_tangent_not_fragment_midpoint():
    face = _vertical_face(0.04, 0.24)
    empty = np.zeros((480, 640), dtype=np.uint8)
    prior = np.eye(4)
    prior[:3, 3] = (0.0, 0.0, 2.30)
    result = _pose_from_face(
        face,
        np.array([0.0, 0.0, -1.0]),
        np.array([0.0, -1.0, 0.0]),
        0.30,
        (250, 100, 390, 220),
        (empty, empty, 0.002),
        "TEST",
        allow_partial=True,
        prior_transform=prior,
    )

    assert result is not None
    assert abs(result.transform[0, 3]) < 1e-12
    assert not result.absolute_anchor
    assert not result.frame_edge_completed
    assert result.source.endswith("_PRIOR_LATERAL_CONSTRAINT")


def test_absolute_direct_face_is_not_replaced_by_biased_prior_fit():
    height, width = 240, 320
    camera_matrix = np.array([
        [400.0, 0.0, 160.0],
        [0.0, 400.0, 100.0],
        [0.0, 0.0, 1.0],
    ])
    image = np.full((height, width, 3), 220, dtype=np.uint8)
    depth = np.full((height, width), np.nan, dtype=np.float32)
    for row in range(101, height):
        floor_range = 0.30 * 400.0 / (row - 100)
        if 0.45 <= floor_range <= 5.0:
            depth[row, :] = floor_range
    cv2.rectangle(image, (100, 120), (220, 160), (95, 88, 73), -1)
    depth[120:161, 100:221] = 2.0
    direct = localize_stone(
        image, depth, camera_matrix, 7, None, None, "legacy"
    )
    assert direct is not None and direct.absolute_anchor
    biased_prior = direct.transform.copy()
    biased_prior[0, 3] += 0.15

    result = localize_stone(
        image,
        depth,
        camera_matrix,
        8,
        None,
        biased_prior,
        "prior_icp",
    )

    assert result is not None
    assert result.absolute_anchor
    assert "PRIOR" not in result.source
    assert abs(result.transform[0, 3]) < 0.01


def test_localizer_uses_existing_six_metre_pipeline_depth_range():
    image, depth, camera_matrix = _synthetic_front_wall(5.5)

    result = localize_stone(
        image, depth, camera_matrix, 17, None, None, "legacy"
    )

    assert result is not None
    assert result.absolute_anchor
    assert result.point_count >= 60
    np.testing.assert_allclose(
        result.transform[:3, 3],
        [0.0, 0.30 - STONE_HEIGHT, 5.5 + 0.30],
        atol=0.035,
    )


def test_localizer_still_rejects_depth_beyond_pipeline_range():
    image, depth, camera_matrix = _synthetic_front_wall(6.2)

    result = localize_stone(
        image, depth, camera_matrix, 19, None, None, "legacy"
    )

    assert result is None


def test_lateral_search_expands_with_calibrated_camera_fov():
    camera_matrix = np.array([
        [465.0, 0.0, 320.0],
        [0.0, 465.0, 240.0],
        [0.0, 0.0, 1.0],
    ])
    points = np.array([
        [-1.60, 0.0, 1.0],
        [-1.90, 0.0, 3.0],
        [-2.30, 0.0, 3.0],
    ])
    mask = _lateral_search_mask(
        points,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        camera_matrix,
        640,
    )

    # Retain the old near +/-1.5 m safety corridor, admit a far in-FOV point,
    # and still reject a point beyond the calibrated horizontal view.
    np.testing.assert_array_equal(mask, [False, True, False])


def test_far_oblique_image_edge_wall_can_cold_start_from_known_width():
    image, depth, camera_matrix, wall_x, front_range = (
        _synthetic_far_image_edge_wall()
    )

    result = localize_stone(
        image, depth, camera_matrix, 23, None, None, "known_fit"
    )

    assert result is not None
    assert result.absolute_anchor
    assert result.frame_edge_completed
    np.testing.assert_allclose(
        result.transform[:3, 3],
        [wall_x, 0.60 - STONE_HEIGHT, front_range + 0.30],
        atol=0.04,
    )


def test_color_candidate_finds_blue_grey_front_face():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[:] = (220, 220, 220)
    cv2.rectangle(image, (80, 100), (240, 153), (95, 88, 73), -1)
    candidate = color_candidate(image)
    assert candidate is not None
    _, _, bbox = candidate
    assert bbox == (80, 100, 241, 154)


def test_color_candidates_retain_large_and_small_proposals_for_depth_check():
    image = np.full((240, 320, 3), 220, dtype=np.uint8)
    cv2.rectangle(image, (10, 80), (210, 135), (95, 88, 73), -1)
    cv2.rectangle(image, (240, 150), (300, 175), (95, 88, 73), -1)
    candidates = color_candidates(image)
    assert len(candidates) == 2
    assert {item[2] for item in candidates} == {
        (10, 80, 211, 136),
        (240, 150, 301, 176),
    }


def test_depth_component_matches_only_overlapping_one_edge_rgb_candidate():
    shape = (480, 640)
    left_mask = np.zeros(shape, dtype=np.uint8)
    right_mask = np.zeros(shape, dtype=np.uint8)
    left_mask[305:345, :79] = 255
    right_mask[323:337, 598:622] = 255
    candidates = [
        (0.8, right_mask, (598, 323, 622, 337)),
        (0.7, left_mask, (0, 305, 79, 345)),
    ]

    matched = _matching_frame_edge_candidate(
        (45, 296, 78, 312), candidates, 640
    )
    assert matched is candidates[1]
    assert _matching_frame_edge_candidate(
        (300, 200, 350, 220), candidates, 640
    ) is None


def test_square_pose_selects_camera_facing_equivalent_y_axis():
    transform = np.eye(4)
    transform[:3, :3] = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    result = canonicalize_square_pose(transform, np.array([0.0, 1.0, 0.0]))
    assert result[:3, 1] @ np.array([0.0, 1.0, 0.0]) > 0.999
    assert np.allclose(result[:3, 3], transform[:3, 3])


def test_project_points_uses_metric_transform_and_intrinsics():
    transform = np.eye(4)
    transform[:3, 3] = (0.0, 0.0, 2.0)
    camera_matrix = np.array([
        [100.0, 0.0, 50.0],
        [0.0, 100.0, 40.0],
        [0.0, 0.0, 1.0],
    ])
    pixels = project_points(
        transform,
        np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.0]]),
        camera_matrix,
    )
    assert np.allclose(pixels, [[50.0, 40.0], [60.0, 35.0]])
