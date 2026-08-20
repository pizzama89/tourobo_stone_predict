"""Known-cuboid projection and RGB-D evidence for missed block tracks."""

from dataclasses import dataclass

import cv2
import numpy as np

from .dataset import BLOCK_DIMS, block_corners


@dataclass(frozen=True)
class ProjectionEvidence:
    """How a remembered cuboid relates to the current camera observation."""

    visibility: str
    pixels: np.ndarray
    bbox: tuple[int, int, int, int] | None
    occluder_ratio: float


def project_known_cuboid(transform_camera, camera_matrix):
    """Project all eight known-size cuboid corners into image coordinates."""
    corners = block_corners(transform_camera, BLOCK_DIMS)
    matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    pixels = np.full((len(corners), 2), np.nan, dtype=np.float64)
    valid = corners[:, 2] > 0.05
    normalized = corners[valid, :2] / corners[valid, 2, None]
    pixels[valid, 0] = matrix[0, 0] * normalized[:, 0] + matrix[0, 2]
    pixels[valid, 1] = matrix[1, 1] * normalized[:, 1] + matrix[1, 2]
    return corners, pixels


def classify_projected_visibility(
    transform_camera,
    camera_matrix,
    depth,
    depth_margin_m=0.05,
    occluder_ratio_threshold=0.15,
):
    """
    Classify a missed remembered block using its known projected volume.

    This does not claim a new observation.  It distinguishes a cuboid whose
    expected image region is covered by nearer Depth from one that is merely
    missed by the detector or has left the image.
    """
    depth = np.asarray(depth, dtype=np.float32)
    height, width = depth.shape[:2]
    corners, pixels = project_known_cuboid(transform_camera, camera_matrix)
    finite = np.isfinite(pixels).all(axis=1)
    if finite.sum() < 4:
        return ProjectionEvidence("OUT_OF_VIEW_PREDICTED", pixels, None, 0.0)

    projected = pixels[finite]
    raw_x1, raw_y1 = np.floor(projected.min(axis=0)).astype(int)
    raw_x2, raw_y2 = np.ceil(projected.max(axis=0)).astype(int)
    if raw_x2 < 0 or raw_y2 < 0 or raw_x1 >= width or raw_y1 >= height:
        return ProjectionEvidence("OUT_OF_VIEW_PREDICTED", pixels, None, 0.0)

    x1 = int(np.clip(raw_x1, 0, width - 1))
    y1 = int(np.clip(raw_y1, 0, height - 1))
    x2 = int(np.clip(raw_x2 + 1, x1 + 1, width))
    y2 = int(np.clip(raw_y2 + 1, y1 + 1, height))
    bbox = (x1, y1, x2, y2)

    silhouette = np.zeros((height, width), dtype=np.uint8)
    hull_points = np.rint(projected).astype(np.int32)
    hull_points[:, 0] = np.clip(hull_points[:, 0], 0, width - 1)
    hull_points[:, 1] = np.clip(hull_points[:, 1], 0, height - 1)
    hull = cv2.convexHull(hull_points)
    cv2.fillConvexPoly(silhouette, hull, 1)
    # Avoid counting foreground only touching the projected outline.
    if int(silhouette.sum()) >= 100:
        silhouette = cv2.erode(silhouette, np.ones((3, 3), np.uint8))

    valid_depth = (
        silhouette.astype(bool)
        & np.isfinite(depth)
        & (depth >= 0.20)
        & (depth <= 8.0)
    )
    valid_count = int(valid_depth.sum())
    if valid_count < 20:
        return ProjectionEvidence(
            "DETECTOR_MISSED_PREDICTED", pixels, bbox, 0.0
        )

    expected_near_depth = float(np.min(corners[corners[:, 2] > 0.05, 2]))
    nearer = valid_depth & (depth < expected_near_depth - depth_margin_m)
    ratio = float(nearer.sum() / valid_count)
    visibility = (
        "OCCLUDED_PREDICTED"
        if ratio >= float(occluder_ratio_threshold)
        else "DETECTOR_MISSED_PREDICTED"
    )
    return ProjectionEvidence(visibility, pixels, bbox, ratio)
