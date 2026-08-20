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

"""Observation-only RGB-D localization of the 600 x 600 x 199 mm wall."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


STONE_WIDTH = 0.600
STONE_DEPTH = 0.600
STONE_HEIGHT = 0.199
MEASURED_WIDTH_RANGE = (0.50, 0.59)
MEASURED_HEIGHT_RANGE = (0.13, 0.19)
MAXIMUM_PLANE_RESIDUAL = 0.0065
EDGE_COMPLETION_MINIMUM_VISIBLE_RATIO = 0.45
MAXIMUM_LOCALIZATION_DEPTH_M = 6.0


@dataclass
class StoneLocalization:
    """Camera optical frame to stone frame localization result."""

    transform: np.ndarray
    confidence: float
    width: float
    height: float
    residual: float
    point_count: int
    bbox: tuple
    rgb_mask: np.ndarray
    top_mask: np.ndarray
    source: str
    shape_support: float = 0.0
    observed_area_ratio: float = 0.0
    valid_point_count: int = 0
    excluded_pixel_count: int = 0
    icp_fitness: float = 0.0
    icp_rmse: float = math.inf
    # True only when this frame independently constrains the stone centre.
    # A narrow single-face fragment normally inherits its tangent coordinate
    # from a prior and must not bootstrap a fixed-frame temporal lock.
    absolute_anchor: bool = False
    horizontal_clipped: bool = False
    frame_edge_completed: bool = False


def _normalize(vector):
    length = float(np.linalg.norm(vector))
    if length < 1e-9:
        raise ValueError("cannot normalize zero vector")
    return np.asarray(vector, dtype=np.float64) / length


def _intrinsics(camera_matrix):
    matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    return matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]


def _points(depth, camera_matrix, mask=None, stride=1):
    fx, fy, cx, cy = _intrinsics(camera_matrix)
    sampled = np.zeros(depth.shape, dtype=bool)
    sampled[::stride, ::stride] = True
    valid = (
        sampled
        & np.isfinite(depth)
        & (depth >= 0.45)
        & (depth <= MAXIMUM_LOCALIZATION_DEPTH_M)
    )
    if mask is not None:
        valid &= mask.astype(bool)
    rows, columns = np.nonzero(valid)
    z = depth[rows, columns].astype(np.float64)
    return np.column_stack((
        (columns - cx) * z / fx,
        (rows - cy) * z / fy,
        z,
    )), rows, columns


def estimate_floor(depth, camera_matrix, seed, valid_mask=None):
    """Estimate floor attitude and camera-to-floor distance from Depth."""
    lower = np.zeros(depth.shape, dtype=bool)
    lower[depth.shape[0] // 2:, :] = True
    if valid_mask is not None:
        lower &= np.asarray(valid_mask, dtype=bool)
    points, _, _ = _points(depth, camera_matrix, lower, stride=6)
    if len(points) < 100:
        return None
    rng = np.random.default_rng(seed)
    best = None
    best_count = 0
    for _ in range(40):
        first, second, third = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(second - first, third - first)
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        if abs(normal[1]) < 0.55:
            continue
        offset = -float(normal @ first)
        if offset < 0.0:
            normal = -normal
            offset = -offset
        if not 0.10 <= offset <= 0.65:
            continue
        inliers = np.abs(points @ normal + offset) < 0.018
        count = int(inliers.sum())
        if count > best_count:
            best = inliers
            best_count = count
    if best is None or best_count < 60:
        return None
    selected = points[best]
    centre = selected.mean(axis=0)
    _, _, vectors = np.linalg.svd(selected - centre, full_matrices=False)
    normal = _normalize(vectors[-1])
    offset = -float(normal @ centre)
    if offset < 0.0:
        normal = -normal
        offset = -offset
    if abs(normal[1]) < 0.55 or not 0.10 <= offset <= 0.65:
        return None
    return normal, offset


def color_candidates(image, maximum=6, allow_partial=False):
    """
    Create RGB proposals without deciding from 2D appearance alone.

    Perspective can connect the blue tape to the blue field or make a small
    tape fragment look more rectangular than the wall.  Consequently this
    function deliberately retains several components.  Metric Depth and the
    known cuboid dimensions make the final selection in ``localize_stone``.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    values = image.astype(np.float32)
    total = np.maximum(values.sum(axis=2), 1.0)
    blue_fraction = values[:, :, 0] / total
    hsv_mask = cv2.inRange(hsv, (88, 25, 45), (115, 130, 180)) > 0
    lab_mask = (
        (lab[:, :, 2] >= 105)
        & (lab[:, :, 2] <= 128)
        & (lab[:, :, 0] >= 45)
        & (lab[:, :, 0] <= 190)
    )
    normalized = (
        (blue_fraction > 0.355)
        & ((values[:, :, 0] - values[:, :, 2]) > 10.0)
    )
    mask = (hsv_mask & (lab_mask | normalized)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    expected_aspect = STONE_WIDTH / STONE_HEIGHT
    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        x, y, width, height = cv2.boundingRect(contour)
        minimum_area = 80 if allow_partial else 180
        minimum_width = 12 if allow_partial else 40
        if area < minimum_area or height < 8 or width < minimum_width:
            continue
        aspect = width / height
        minimum_aspect = 0.30 if allow_partial else 1.4
        if not minimum_aspect <= aspect <= 6.0:
            continue
        rectangularity = min(1.0, area / (width * height))
        score = math.exp(-1.4 * abs(math.log(aspect / expected_aspect)))
        score *= 0.35 + 0.65 * rectangularity
        component = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(component, [contour], -1, 255, -1)
        candidates.append((score, component, (x, y, x + width, y + height)))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[:maximum]


def color_candidate(image):
    """Return the best 2D proposal for backwards compatibility and tests."""
    candidates = color_candidates(image, maximum=1)
    return candidates[0] if candidates else None


def _ground_basis(up):
    forward = np.array([0.0, 0.0, 1.0])
    forward -= up * float(up @ forward)
    forward = _normalize(forward)
    right = _normalize(np.cross(forward, up))
    return right, _normalize(np.cross(up, right))


def _lateral_search_mask(
    points,
    right,
    forward,
    camera_matrix,
    image_width,
    minimum_half_width_m=1.5,
):
    """Keep a near-field metric corridor that expands to the camera FOV.

    A fixed +/-1.5 m corridor becomes an unintended angular crop as range
    grows (only +/-22 degrees at 3.8 m), even though the object remains inside
    a D435-like horizontal FOV.  Expanding the far-field corridor with the
    calibrated half-FOV preserves the original near-field false-positive gate
    without discarding valid oblique image-edge observations.
    """
    points = np.asarray(points, dtype=np.float64)
    fx, _, cx, _ = _intrinsics(camera_matrix)
    if points.ndim != 2 or points.shape[1] != 3 or fx <= 0.0:
        return np.zeros(len(points), dtype=bool)
    half_span_px = max(float(cx), float(image_width - 1) - float(cx))
    # Five percent covers the small optical/ground-basis difference introduced
    # by camera pitch and floor-plane estimation near an image boundary.
    half_fov_tangent = 1.05 * half_span_px / fx
    forward_range = np.maximum(points @ forward, 0.0)
    lateral_limit = np.maximum(
        float(minimum_half_width_m), half_fov_tangent * forward_range
    )
    return np.abs(points @ right) <= lateral_limit


def _matching_frame_edge_candidate(bbox, candidates, image_width):
    """Match a Depth top component to a one-sided RGB crop proposal."""
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    best = None
    for candidate in candidates:
        cx1, cy1, cx2, cy2 = candidate[2]
        left_clipped = cx1 <= 2
        right_clipped = cx2 >= image_width - 2
        if left_clipped == right_clipped:
            continue
        horizontal_overlap = max(0, min(x2, cx2) - max(x1, cx1))
        if horizontal_overlap < 0.60 * min(width, max(1, cx2 - cx1)):
            continue
        vertical_overlap = max(0, min(y2, cy2) - max(y1, cy1))
        vertical_gap = max(0, max(y1, cy1) - min(y2, cy2))
        allowed_gap = max(6, int(0.50 * max(y2 - y1, cy2 - cy1)))
        if vertical_overlap == 0 and vertical_gap > allowed_gap:
            continue
        score = horizontal_overlap + vertical_overlap - vertical_gap
        if best is None or score > best[0]:
            best = (score, candidate)
    return None if best is None else best[1]


def _fit_face(points, up, forward, seed):
    if len(points) < 80:
        return None
    rng = np.random.default_rng(seed)
    best = None
    best_count = 0
    for _ in range(80):
        first, second, third = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(second - first, third - first)
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        normal -= up * float(normal @ up)
        if np.linalg.norm(normal) < 0.75:
            continue
        normal = _normalize(normal)
        if abs(normal @ forward) < 0.65:
            continue
        offset = -float(normal @ first)
        inliers = np.abs(points @ normal + offset) <= 0.012
        count = int(inliers.sum())
        if count > best_count:
            best = inliers
            best_count = count
    if best is None or best_count < 60:
        return None
    face = points[best]
    centre = face.mean(axis=0)
    _, _, vectors = np.linalg.svd(face - centre, full_matrices=False)
    normal = vectors[-1]
    normal -= up * float(normal @ up)
    normal = _normalize(normal)
    if normal @ centre > 0.0:
        normal = -normal
    residual = float(np.median(np.abs(face @ normal - normal @ centre)))
    return normal, face, residual


def _frame_edge_completion_shift(
    stone_x,
    face_point,
    measured_width,
    bbox,
    image_width,
    edge_margin_px=2,
):
    """Return a known-width centre correction along ``stone_x``.

    A single vertical face normally cannot reveal where its hidden tangent
    extent ends.  When exactly one horizontal side of its RGB proposal touches
    the image boundary, however, the opposite proposal edge is the observable
    object edge and the 600 mm known width completes the cropped half.  The
    sign is derived from the perspective derivative of normalized image x, so
    this also works when ``stone_x`` points toward camera -x or has optical-z
    component under an oblique view.

    The return value is a signed scalar in metres to add as
    ``stone_x * shift``.  Zero means that the crop geometry is not usable.
    """
    width = float(measured_width)
    image_width = int(image_width)
    if (
        not math.isfinite(width)
        or width <= 0.0
        or width >= MEASURED_WIDTH_RANGE[0]
        or image_width <= 0
    ):
        return 0.0
    x1, _, x2, _ = bbox
    left_clipped = float(x1) <= float(edge_margin_px)
    right_clipped = float(x2) >= float(image_width - edge_margin_px)
    if left_clipped == right_clipped:
        # Neither edge gives extra information, while two clipped edges leave
        # both object boundaries unknown.
        return 0.0

    axis = _normalize(stone_x)
    point = np.asarray(face_point, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all() or point[2] <= 0.05:
        return 0.0
    # d(x/z)/ds for point + s*stone_x.  Intrinsic fx is positive and does not
    # affect its sign.
    image_derivative = (
        axis[0] * point[2] - point[0] * axis[2]
    ) / (point[2] * point[2])
    if abs(image_derivative) < 1e-9:
        return 0.0
    hidden_screen_sign = 1.0 if right_clipped else -1.0
    axis_screen_sign = 1.0 if image_derivative > 0.0 else -1.0
    missing_half = max(0.0, STONE_WIDTH - width) / 2.0
    return float(hidden_screen_sign * axis_screen_sign * missing_half)


def _frame_edge_boundary_shift(
    stone_x,
    face,
    normal,
    current_center,
    bbox,
    camera_matrix,
    image_width,
    expected_shift,
    edge_margin_px=2,
    maximum_edge_gap_px=8,
):
    """Use the non-clipped RGB edge to refine a known-width completion."""
    if camera_matrix is None or expected_shift == 0.0:
        return None
    left_clipped = float(bbox[0]) <= float(edge_margin_px)
    right_clipped = float(bbox[2]) >= float(image_width - edge_margin_px)
    if left_clipped == right_clipped:
        return None
    face = np.asarray(face, dtype=np.float64)
    if face.ndim != 2 or face.shape[1] != 3 or len(face) == 0:
        return None
    fx, fy, cx, cy = _intrinsics(camera_matrix)
    valid = np.isfinite(face).all(axis=1) & (face[:, 2] > 0.05)
    if not valid.any():
        return None
    face = face[valid]
    projected_u = fx * face[:, 0] / face[:, 2] + cx
    projected_v = fy * face[:, 1] / face[:, 2] + cy
    visible_u = float(bbox[2] if left_clipped else bbox[0])
    fitted_outer_u = float(
        np.max(projected_u) if left_clipped else np.min(projected_u)
    )
    if abs(fitted_outer_u - visible_u) > float(maximum_edge_gap_px):
        return None

    ray = np.array([
        (visible_u - cx) / fx,
        (float(np.median(projected_v)) - cy) / fy,
        1.0,
    ])
    plane_normal = _normalize(normal)
    denominator = float(plane_normal @ ray)
    if abs(denominator) < 1e-8:
        return None
    distance = float(np.median(face @ plane_normal)) / denominator
    if not math.isfinite(distance) or distance <= 0.05:
        return None
    edge_point = ray * distance
    axis = _normalize(stone_x)
    centre = np.asarray(current_center, dtype=np.float64)
    image_derivative = (
        axis[0] * edge_point[2] - edge_point[0] * axis[2]
    ) / (edge_point[2] * edge_point[2])
    if abs(image_derivative) < 1e-9:
        return None
    hidden_screen_sign = 1.0 if right_clipped else -1.0
    axis_screen_sign = 1.0 if image_derivative > 0.0 else -1.0
    target_coordinate = (
        float(edge_point @ axis)
        + hidden_screen_sign * axis_screen_sign * STONE_WIDTH / 2.0
    )
    shift = target_coordinate - float(centre @ axis)
    # A distant union component can also make a bbox touch one frame edge.
    # Require agreement with the independent visible-span completion before
    # allowing the RGB boundary to define an absolute centre.
    if shift * expected_shift <= 0.0:
        return None
    if abs(shift) > abs(expected_shift) + 0.050:
        return None
    return float(shift)


def _pose_from_face(
    face,
    normal,
    up,
    floor_offset,
    bbox,
    masks,
    source,
    allow_partial=False,
    prior_transform=None,
    camera_matrix=None,
    require_boundary_completion=False,
):
    stone_y = _normalize(-normal)
    stone_x = _normalize(np.cross(stone_y, up))
    x_values = face @ stone_x
    y_values = face @ stone_y
    heights = face @ up + floor_offset
    x_low, x_high = np.percentile(x_values, (2, 98))
    h_low, h_high = np.percentile(heights, (2, 98))
    front_top = (
        stone_x * (x_low + x_high) / 2
        + stone_y * float(np.median(y_values))
        + up * (STONE_HEIGHT - floor_offset)
    )
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((stone_x, stone_y, up))
    transform[:3, 3] = front_top + stone_y * STONE_DEPTH / 2
    width = float(x_high - x_low)
    height = float(h_high - h_low)
    residual = float(masks[2])
    width_range = (0.14, 0.66) if allow_partial else MEASURED_WIDTH_RANGE
    height_range = (0.055, 0.215) if allow_partial else MEASURED_HEIGHT_RANGE
    if not width_range[0] <= width <= width_range[1]:
        return None
    if not height_range[0] <= height <= height_range[1]:
        return None
    if residual > MAXIMUM_PLANE_RESIDUAL:
        return None
    image_width = int(masks[0].shape[1])
    left_clipped = bbox[0] <= 2
    right_clipped = bbox[2] >= image_width - 2
    horizontal_clipped = bool(left_clipped or right_clipped)
    edge_shift = 0.0
    if allow_partial:
        edge_shift = _frame_edge_completion_shift(
            stone_x,
            front_top,
            width,
            bbox,
            image_width,
        )
        boundary_shift = _frame_edge_boundary_shift(
            stone_x,
            face,
            normal,
            transform[:3, 3],
            bbox,
            camera_matrix,
            image_width,
            edge_shift,
        )
        if boundary_shift is not None:
            edge_shift = boundary_shift
        elif require_boundary_completion:
            # A frame-edge bbox borrowed from an RGB proposal is only a hint:
            # it can overlap an unrelated depth component.  Do not turn that
            # hint into an absolute metric anchor unless its visible outer
            # boundary also agrees with the fitted physical face.
            edge_shift = 0.0
        transform[:3, 3] += stone_x * edge_shift
    frame_edge_completed = abs(edge_shift) > 1e-9
    full_face_anchor = (
        width >= MEASURED_WIDTH_RANGE[0]
        and height >= MEASURED_HEIGHT_RANGE[0]
        and not horizontal_clipped
    )
    # A sufficiently large one-sided crop still supplies an absolute tangent
    # coordinate: its visible outer edge plus the known 600 mm width determine
    # the centre.  Very small slivers are corrected for display/prior use but
    # remain unsafe as a cold-start temporal anchor.
    edge_completed_anchor = (
        frame_edge_completed
        and width >= EDGE_COMPLETION_MINIMUM_VISIBLE_RATIO * STONE_WIDTH
        and height >= MEASURED_HEIGHT_RANGE[0]
    )
    absolute_anchor = bool(full_face_anchor or edge_completed_anchor)
    observed_area_ratio = min(1.0, width / STONE_WIDTH) * min(
        1.0, height / STONE_HEIGHT
    )
    if allow_partial:
        # The visible fragment is not expected to have the CAD dimensions.
        # Confidence reflects the observed area rather than penalizing its
        # missing span as a shape error.
        confidence = 0.45 + 0.55 * observed_area_ratio
    else:
        confidence = math.exp(-abs(width - STONE_WIDTH) / 0.10)
        confidence *= math.exp(-abs(height - STONE_HEIGHT) / 0.06)
    confidence *= math.exp(-residual / 0.018)
    result = StoneLocalization(
        transform,
        confidence,
        width,
        height,
        residual,
        len(face),
        bbox,
        masks[0],
        masks[1],
        source,
        observed_area_ratio=observed_area_ratio,
        absolute_anchor=absolute_anchor,
        horizontal_clipped=horizontal_clipped,
        frame_edge_completed=frame_edge_completed,
    )
    if frame_edge_completed:
        result.source += "_FRAME_EDGE_COMPLETED"
    if prior_transform is not None and not absolute_anchor:
        # A single fragment cannot determine the centre along the face.  The
        # fixed wall's short-term prior supplies only that weak coordinate;
        # face depth, yaw and height remain current RGB-D measurements.
        prior = np.asarray(prior_transform, dtype=np.float64)
        delta = prior[:3, 3] - result.transform[:3, 3]
        result.transform[:3, 3] += stone_x * float(delta @ stone_x)
        result.source += "_PRIOR_LATERAL_CONSTRAINT"
        result.confidence *= 0.92
    return result


def canonicalize_square_pose(transform, forward):
    """
    Choose the camera-facing representative of four equivalent yaws.

    A 600 x 600 mm unmarked square has no observable distinction between
    rotations separated by 90 degrees.  Selecting the +y axis most aligned
    with camera-forward prevents a side face from causing an arbitrary 90
    degree jump while preserving the exact same cuboid geometry.
    """
    transform = np.asarray(transform, dtype=np.float64).copy()
    forward = _normalize(forward)
    best_rotation = None
    best_score = -math.inf
    for quarter_turn in range(4):
        angle = quarter_turn * math.pi / 2.0
        cosine, sine = math.cos(angle), math.sin(angle)
        symmetry = np.array([
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ])
        rotation = transform[:3, :3] @ symmetry
        score = float(rotation[:, 1] @ forward)
        if score > best_score:
            best_rotation = rotation
            best_score = score
    transform[:3, :3] = best_rotation
    return transform


def _surface_score(local_points):
    """Score points lying on the four known vertical cuboid surfaces."""
    x_values = local_points[:, 0]
    y_values = local_points[:, 1]
    inside = (
        (np.abs(x_values) <= STONE_WIDTH / 2.0 + 0.040)
        & (np.abs(y_values) <= STONE_DEPTH / 2.0 + 0.040)
    )
    distances = np.minimum(
        np.abs(np.abs(x_values) - STONE_WIDTH / 2.0),
        np.abs(np.abs(y_values) - STONE_DEPTH / 2.0),
    )
    supported = inside & (distances <= 0.012)
    count = int(supported.sum())
    if count == 0:
        return -math.inf, 0, math.inf, int(inside.sum())
    residual = float(np.median(distances[supported]))
    score = count - 1500.0 * residual
    return score, count, residual, int(inside.sum())


def _refine_known_box(
    depth,
    camera_matrix,
    up,
    floor_offset,
    forward,
    result,
    valid_mask=None,
):
    """Refine a face pose against all visible surfaces of the known cuboid."""
    transform = canonicalize_square_pose(result.transform, forward)
    validated_transform = transform.copy()
    points, _, _ = _points(depth, camera_matrix, valid_mask, stride=3)
    heights = points @ up + floor_offset
    differences = points - transform[:3, 3]
    horizontal = differences - np.outer(differences @ up, up)
    selected = (
        (heights >= 0.012)
        & (heights <= STONE_HEIGHT + 0.018)
        & (np.linalg.norm(horizontal, axis=1) <= 0.75)
    )
    points = points[selected]
    if len(points) < 160:
        result.transform = transform
        return result

    # The vertical face RANSAC is more precise for yaw than a discrete box
    # search.  The second visible surface is therefore used to refine only
    # the otherwise weakly constrained centre translation.
    rotation = transform[:3, :3]
    local = (rotation.T @ (points - transform[:3, 3]).T).T
    # Coarse-to-fine XY search.  It is bounded to 70 mm, so unrelated nearby
    # geometry cannot pull a previously dimension-validated face far away.
    best_shift = None
    for step, radius in ((0.010, 0.060), (0.005, 0.010)):
        centre_x = 0.0 if best_shift is None else best_shift[1]
        centre_y = 0.0 if best_shift is None else best_shift[2]
        for shift_x in np.arange(centre_x - radius, centre_x + radius + 1e-9, step):
            for shift_y in np.arange(centre_y - radius, centre_y + radius + 1e-9, step):
                shifted = local - np.array([shift_x, shift_y, 0.0])
                score, count, residual, inside_count = _surface_score(shifted)
                score -= 15.0 * (shift_x * shift_x + shift_y * shift_y)
                if best_shift is None or score > best_shift[0]:
                    best_shift = (
                        score,
                        float(shift_x),
                        float(shift_y),
                        count,
                        residual,
                        inside_count,
                    )

    _, shift_x, shift_y, count, _, inside_count = best_shift
    result.shape_support = count / max(1, inside_count)
    shifted = local - np.array([shift_x, shift_y, 0.0])
    x_distance = np.abs(np.abs(shifted[:, 0]) - STONE_WIDTH / 2.0)
    y_distance = np.abs(np.abs(shifted[:, 1]) - STONE_DEPTH / 2.0)
    inside = (
        (np.abs(shifted[:, 0]) <= STONE_WIDTH / 2.0 + 0.040)
        & (np.abs(shifted[:, 1]) <= STONE_DEPTH / 2.0 + 0.040)
    )
    supported = inside & (np.minimum(x_distance, y_distance) <= 0.012)
    surface_axes = np.argmin(
        np.column_stack((x_distance, y_distance)), axis=1
    )
    minimum_face_points = max(12, int(0.12 * count))
    x_face_observed = int((supported & (surface_axes == 0)).sum()) >= (
        minimum_face_points
    )
    y_face_observed = int((supported & (surface_axes == 1)).sum()) >= (
        minimum_face_points
    )
    # A single near-frontal face has no metric evidence for translation along
    # that face.  Only apply the optimization when two visible cuboid faces
    # produce strong support; otherwise use it as validation and retain the
    # more accurate face-RANSAC pose.
    # Aggregate support alone does not prove that centre translation is fully
    # observable.  A dominant front face plus a tiny side-face sliver can pass
    # 0.58 and pull the centre toward the sliver by one or more search cells.
    # Require the same 12% support on both perpendicular faces as prior ICP.
    # Until then this remains validation only, preserving a metric frame-edge
    # completion (visible physical edge + known 600 mm width) when available.
    if (
        result.shape_support >= 0.58
        and x_face_observed
        and y_face_observed
    ):
        transform[:3, :3] = rotation
        transform[:3, 3] += rotation @ np.array([shift_x, shift_y, 0.0])
        result.transform = transform
        result.source += "_KNOWN_BOX_REFINED"
    else:
        result.transform = validated_transform
        result.source += "_KNOWN_BOX_VALIDATED"
    result.confidence *= 0.70 + 0.30 * min(1.0, result.shape_support / 0.55)
    return result


def _condition_prior_to_floor(prior_transform, up, floor_offset):
    """Enforce the known top height and gravity direction on a motion prior.

    Planar odometry can be temporarily inconsistent with the rendered camera
    while a freshly spawned robot settles onto its wheels.  A prior created in
    that interval must not keep a vertical bias forever: the current RGB-D
    floor plane observes both gravity and the wall's known 199 mm top height.
    """
    transform = np.asarray(prior_transform, dtype=np.float64).copy()
    up = _normalize(up)
    stone_x = transform[:3, 0] - up * float(transform[:3, 0] @ up)
    if np.linalg.norm(stone_x) < 1e-8:
        stone_y = transform[:3, 1] - up * float(transform[:3, 1] @ up)
        if np.linalg.norm(stone_y) < 1e-8:
            raise ValueError("stone prior has no horizontal axis")
        stone_y = _normalize(stone_y)
        stone_x = _normalize(np.cross(stone_y, up))
    else:
        stone_x = _normalize(stone_x)
    stone_y = _normalize(np.cross(up, stone_x))
    transform[:3, :3] = np.column_stack((stone_x, stone_y, up))
    current_top_height = float(transform[:3, 3] @ up + floor_offset)
    transform[:3, 3] += up * (STONE_HEIGHT - current_top_height)
    return transform


def _prior_known_box_fit(
    depth,
    camera_matrix,
    valid_mask,
    prior_transform,
    up,
    floor_offset,
):
    """Register partial visible surfaces to the known box near a motion prior."""
    if prior_transform is None:
        return None
    points, _, _ = _points(depth, camera_matrix, valid_mask, stride=2)
    if len(points) < 60:
        return None
    prior = _condition_prior_to_floor(prior_transform, up, floor_offset)
    prior_local = (prior[:3, :3].T @ (points - prior[:3, 3]).T).T
    near = (
        (np.abs(prior_local[:, 0]) <= STONE_WIDTH / 2 + 0.09)
        & (np.abs(prior_local[:, 1]) <= STONE_DEPTH / 2 + 0.09)
        & (prior_local[:, 2] >= -STONE_HEIGHT - 0.045)
        & (prior_local[:, 2] <= 0.045)
    )
    points = points[near]
    if len(points) < 45:
        return None

    best = None
    for yaw_degrees in (-4.0, -2.0, 0.0, 2.0, 4.0):
        angle = math.radians(yaw_degrees)
        cosine, sine = math.cos(angle), math.sin(angle)
        yaw = np.array([
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ])
        rotation = prior[:3, :3] @ yaw
        for shift_x in (-0.03, -0.015, 0.0, 0.015, 0.03):
            for shift_y in (-0.03, -0.015, 0.0, 0.015, 0.03):
                transform = prior.copy()
                transform[:3, :3] = rotation
                transform[:3, 3] += prior[:3, :3] @ np.array([
                    shift_x, shift_y, 0.0
                ])
                local = (rotation.T @ (points - transform[:3, 3]).T).T
                inside = (
                    (np.abs(local[:, 0]) <= STONE_WIDTH / 2 + 0.035)
                    & (np.abs(local[:, 1]) <= STONE_DEPTH / 2 + 0.035)
                    & (local[:, 2] >= -STONE_HEIGHT - 0.025)
                    & (local[:, 2] <= 0.025)
                )
                surface_distance = np.minimum.reduce((
                    np.abs(np.abs(local[:, 0]) - STONE_WIDTH / 2),
                    np.abs(np.abs(local[:, 1]) - STONE_DEPTH / 2),
                    np.abs(local[:, 2]),
                ))
                supported = inside & (surface_distance <= 0.018)
                count = int(supported.sum())
                if count < 35:
                    continue
                residual = float(np.sqrt(np.mean(
                    np.square(surface_distance[supported])
                )))
                score = count - 1800.0 * residual
                if best is None or score > best[0]:
                    best = (
                        score,
                        transform,
                        local[supported],
                        points[supported],
                        count,
                        residual,
                        yaw_degrees,
                        shift_x,
                        shift_y,
                    )
    if best is None:
        return None
    (
        _, transform, supported_points, supported_camera, count, residual,
        yaw_degrees, shift_x, shift_y,
    ) = best
    surface_axes = np.argmin(np.column_stack((
        np.abs(np.abs(supported_points[:, 0]) - STONE_WIDTH / 2),
        np.abs(np.abs(supported_points[:, 1]) - STONE_DEPTH / 2),
        np.abs(supported_points[:, 2]),
    )), axis=1)
    # A single face constrains translation only along its normal.  Reject the
    # tangential ICP component that otherwise walks toward an occlusion edge
    # by one grid cell every frame.
    x_face_observed = int((surface_axes == 0).sum()) >= max(
        12, int(0.12 * count)
    )
    y_face_observed = int((surface_axes == 1).sum()) >= max(
        12, int(0.12 * count)
    )
    if not x_face_observed:
        shift_x = 0.0
    if not y_face_observed:
        shift_y = 0.0
    angle = math.radians(yaw_degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    yaw = np.array([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ])
    transform = prior.copy()
    # Full planar correction is observable only when two perpendicular
    # vertical faces survive.  With one face, ICP is a validation step and
    # the relative-motion prior is retained to prevent tangential drift.
    if x_face_observed and y_face_observed:
        transform[:3, :3] = prior[:3, :3] @ yaw
        transform[:3, 3] += prior[:3, :3] @ np.array([
            shift_x, shift_y, 0.0
        ])
    supported_points = (
        transform[:3, :3].T @ (supported_camera - transform[:3, 3]).T
    ).T
    corrected_distances = np.minimum.reduce((
        np.abs(np.abs(supported_points[:, 0]) - STONE_WIDTH / 2),
        np.abs(np.abs(supported_points[:, 1]) - STONE_DEPTH / 2),
        np.abs(supported_points[:, 2]),
    ))
    residual = float(np.sqrt(np.mean(np.square(corrected_distances))))
    x_span = float(np.ptp(supported_points[:, 0]))
    z_span = float(np.ptp(supported_points[:, 2]))
    visible_ratio = min(1.0, x_span / STONE_WIDTH) * min(
        1.0, z_span / STONE_HEIGHT
    )
    fitness = count / max(1, len(points))
    confidence = math.exp(-residual / 0.018) * (
        0.45 + 0.55 * min(1.0, fitness / 0.45)
    )
    empty = np.zeros(depth.shape, np.uint8)
    pixels = project_points(transform, STONE_BOX_CORNERS, camera_matrix)
    finite_pixels = pixels[np.isfinite(pixels).all(axis=1)]
    if len(finite_pixels):
        low = np.floor(finite_pixels.min(axis=0)).astype(int)
        high = np.ceil(finite_pixels.max(axis=0)).astype(int)
        bbox = (int(low[0]), int(low[1]), int(high[0]), int(high[1]))
    else:
        bbox = (0, 0, 0, 0)
    return StoneLocalization(
        transform=transform,
        confidence=float(confidence),
        width=min(STONE_WIDTH, x_span),
        height=min(STONE_HEIGHT, z_span),
        residual=residual,
        point_count=count,
        bbox=bbox,
        rgb_mask=empty,
        top_mask=empty,
        source="PARTIAL_KNOWN_BOX_PRIOR_ICP",
        shape_support=float(fitness),
        observed_area_ratio=float(visible_ratio),
        icp_fitness=float(fitness),
        icp_rmse=residual,
        absolute_anchor=False,
        horizontal_clipped=bool(
            bbox[0] <= 2 or bbox[2] >= depth.shape[1] - 2
        ),
        frame_edge_completed=False,
    )


def project_points(transform, points, camera_matrix):
    """Project stone-frame points into the RGB image."""
    fx, fy, cx, cy = _intrinsics(camera_matrix)
    camera_points = (
        (np.asarray(transform)[:3, :3] @ np.asarray(points).T).T
        + np.asarray(transform)[:3, 3]
    )
    pixels = np.full((len(camera_points), 2), np.nan, dtype=np.float64)
    valid = camera_points[:, 2] > 0.05
    pixels[valid, 0] = fx * camera_points[valid, 0] / camera_points[valid, 2] + cx
    pixels[valid, 1] = fy * camera_points[valid, 1] / camera_points[valid, 2] + cy
    return pixels


STONE_BOX_CORNERS = np.array([
    [x_value, y_value, z_value]
    for z_value in (0.0, -STONE_HEIGHT)
    for y_value in (-STONE_DEPTH / 2.0, STONE_DEPTH / 2.0)
    for x_value in (-STONE_WIDTH / 2.0, STONE_WIDTH / 2.0)
])

STONE_BOX_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def localize_stone(
    image,
    depth,
    camera_matrix,
    seed=2701,
    valid_mask=None,
    prior_transform=None,
    strategy="legacy",
):
    """
    Estimate ``T_camera_stone`` from full or block-excluded RGB-D.

    ``strategy=legacy`` preserves the original full-face gates.  ``partial``
    accepts disconnected visible fragments under the known dimensions, while
    ``prior_icp`` additionally registers the surviving surfaces near the
    short-term motion prior.
    """
    if strategy not in {"legacy", "partial", "known_fit", "icp", "prior_icp"}:
        raise ValueError(f"unknown stone strategy: {strategy}")
    if valid_mask is None:
        valid_mask = (
            np.isfinite(depth)
            & (depth >= 0.45)
            & (depth <= MAXIMUM_LOCALIZATION_DEPTH_M)
        )
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
    excluded_pixel_count = int(valid_mask.size - valid_mask.sum())
    floor = estimate_floor(depth, camera_matrix, seed, valid_mask)
    empty_mask = np.zeros(depth.shape, np.uint8)
    if floor is None:
        return None
    up, floor_offset = floor
    right, forward = _ground_basis(up)
    color_results = []
    rgb_candidates = color_candidates(
        image, maximum=10, allow_partial=strategy != "legacy"
    )
    candidates = list(rgb_candidates)
    if strategy != "legacy" and len(candidates) > 1:
        # Treat separated stone fragments as one physical face.  A fallen
        # block can split the blue-grey proposal into left and right islands.
        union = np.zeros(depth.shape, np.uint8)
        for _, candidate_mask, _ in candidates:
            union |= candidate_mask
        rows, columns = np.nonzero(union)
        if len(rows):
            bbox = (
                int(columns.min()), int(rows.min()),
                int(columns.max() + 1), int(rows.max() + 1),
            )
            candidates = [(1.0, union, bbox)] + candidates
    for candidate_index, candidate in enumerate(candidates):
        _, rgb_mask, bbox = candidate
        expanded = (
            (cv2.dilate(rgb_mask, np.ones((5, 5), np.uint8)) > 0)
            & valid_mask
        )
        points, _, _ = _points(depth, camera_matrix, expanded)
        heights = points @ up + floor_offset
        plausible = (
            (heights >= 0.010)
            & (heights <= STONE_HEIGHT + 0.025)
            & _lateral_search_mask(
                points,
                right,
                forward,
                camera_matrix,
                image.shape[1],
            )
        )
        fitted = _fit_face(
            points[plausible], up, forward, seed + 1 + candidate_index
        )
        if fitted is not None:
            normal, face, residual = fitted
            result = _pose_from_face(
                face,
                normal,
                up,
                floor_offset,
                bbox,
                (rgb_mask, empty_mask, residual),
                "RGB_DEPTH_RANSAC",
                allow_partial=strategy != "legacy",
                prior_transform=prior_transform,
                camera_matrix=camera_matrix,
                require_boundary_completion=True,
            )
            if result is not None:
                if strategy in {"legacy", "icp", "prior_icp"}:
                    result = _refine_known_box(
                        depth,
                        camera_matrix,
                        up,
                        floor_offset,
                        forward,
                        result,
                        valid_mask,
                    )
                result.valid_point_count = int(valid_mask.sum())
                result.excluded_pixel_count = excluded_pixel_count
                score = result.confidence * (0.5 + 0.5 * result.shape_support)
                # A union proposal can have a slightly higher scalar score
                # than a valid one-sided known-width completion.  Prefer the
                # independently anchored result before comparing quality.
                color_results.append(
                    ((bool(result.absolute_anchor), score), result)
                )
    if color_results:
        result = max(color_results, key=lambda item: item[0])[1]
        if strategy == "prior_icp" and prior_transform is not None:
            prior_result = _prior_known_box_fit(
                depth, camera_matrix, valid_mask, prior_transform,
                up, floor_offset,
            )
            if (
                prior_result is not None
                and not result.absolute_anchor
                and prior_result.confidence >= 0.65 * result.confidence
            ):
                prior_result.valid_point_count = int(valid_mask.sum())
                prior_result.excluded_pixel_count = excluded_pixel_count
                return prior_result
        return result

    if strategy == "prior_icp" and prior_transform is not None:
        result = _prior_known_box_fit(
            depth, camera_matrix, valid_mask, prior_transform,
            up, floor_offset,
        )
        if result is not None:
            result.valid_point_count = int(valid_mask.sum())
            result.excluded_pixel_count = excluded_pixel_count
            return result

    # Depth-only fallback: locate the known-height horizontal strip, then its
    # adjacent front plane. This complements brief RGB proposal failures.
    points, rows, columns = _points(depth, camera_matrix, valid_mask)
    heights = points @ up + floor_offset
    top_mask = np.zeros(depth.shape, np.uint8)
    selected = np.abs(heights - STONE_HEIGHT) <= 0.025
    top_mask[rows[selected], columns[selected]] = 255
    top_mask = cv2.morphologyEx(top_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    top_mask = cv2.morphologyEx(top_mask, cv2.MORPH_CLOSE, np.ones((5, 13), np.uint8))
    contours, _ = cv2.findContours(top_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    options = []
    for contour in contours:
        component = np.zeros(depth.shape, np.uint8)
        cv2.drawContours(component, [contour], -1, 255, -1)
        top_points, _, _ = _points(
            depth, camera_matrix, component.astype(bool) & valid_mask
        )
        if len(top_points) < 35:
            continue
        x_values = top_points @ right
        q_values = top_points @ forward
        width = np.percentile(x_values, 98) - np.percentile(x_values, 2)
        extent = np.percentile(q_values, 98) - np.percentile(q_values, 2)
        if 0.35 <= width <= 0.85 and 0.04 <= extent <= 0.90:
            score = math.exp(-abs(width - STONE_WIDTH) / 0.16)
            options.append((score, contour, top_points))
    if not options:
        return None
    _, contour, top_points = max(options, key=lambda item: item[0])
    top_x = top_points @ right
    top_q = top_points @ forward
    x_centre = (np.percentile(top_x, 2) + np.percentile(top_x, 98)) / 2
    front = float(np.percentile(top_q, 2))
    all_points, _, _ = _points(depth, camera_matrix, valid_mask)
    all_heights = all_points @ up + floor_offset
    region = (
        (all_heights >= 0.015)
        & (all_heights <= STONE_HEIGHT - 0.009)
        & (np.abs(all_points @ right - x_centre) <= 0.38)
        & (all_points @ forward >= front - 0.13)
        & (all_points @ forward <= front + 0.16)
    )
    fitted = _fit_face(all_points[region], up, forward, seed + 2)
    if fitted is None:
        return None
    normal, face, residual = fitted
    x, y, width, height = cv2.boundingRect(contour)
    top_bbox = (x, y, x + width, y + height)
    edge_candidate = _matching_frame_edge_candidate(
        top_bbox, rgb_candidates, image.shape[1]
    )
    if edge_candidate is None:
        pose_bbox = top_bbox
        pose_rgb_mask = empty_mask
    else:
        # The horizontal top contour may start inboard from the image edge
        # even when the corresponding vertical RGB face is cropped there.
        # Carry only a geometrically matched, exactly-one-edge proposal into
        # the known-width completion; unrelated RGB islands remain excluded.
        _, pose_rgb_mask, pose_bbox = edge_candidate
    result = _pose_from_face(
        face,
        normal,
        up,
        floor_offset,
        pose_bbox,
        (pose_rgb_mask, top_mask, residual),
        "DEPTH_TOP_FRONT_RANSAC",
        allow_partial=strategy != "legacy",
        prior_transform=prior_transform,
        camera_matrix=camera_matrix,
        require_boundary_completion=edge_candidate is not None,
    )
    if result is None:
        return None
    if strategy in {"legacy", "icp", "prior_icp"}:
        result = _refine_known_box(
            depth,
            camera_matrix,
            up,
            floor_offset,
            forward,
            result,
            valid_mask,
        )
    result.valid_point_count = int(valid_mask.sum())
    result.excluded_pixel_count = excluded_pixel_count
    return result
