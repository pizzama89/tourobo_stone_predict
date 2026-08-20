"""Depth extraction, 3D cuboid estimation and conservative state geometry."""

from dataclasses import dataclass, field
import itertools
import math

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .dataset import BLOCK_DIMS, convex_polygons_intersect


STONE_HALF = 0.300


@dataclass
class PointObservation:
    """Depth samples isolated for one YOLO candidate."""

    points_camera: np.ndarray
    pixels: np.ndarray
    mask: np.ndarray
    median_depth: float
    purity: float
    cluster_count: int
    source: str


@dataclass
class PoseEstimate:
    """Complete or centre-only block pose estimate."""

    transform_camera: np.ndarray
    transform_stone: np.ndarray
    dimensions: np.ndarray
    residual_m: float
    point_count: int
    method: str
    confidence: float
    footprint: np.ndarray
    # Known-cuboid observability diagnostics.  Defaults keep the positional
    # constructor and all non-cuboid estimators backwards compatible.
    face_support_counts: tuple[int, int, int] = (0, 0, 0)
    visible_spans_m: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    observable_axes: tuple[bool, bool, bool] = (False, False, False)
    absolute_anchor: bool = False
    prior_constrained_axes: tuple[bool, bool, bool] = (False, False, False)
    symmetry_index: int = 0


def cuboid_symmetries(axis_tolerance_m=0.010):
    """Return proper rotations indistinguishable for the near-square block.

    The 218.5 and 210 mm axes are intentionally treated as interchangeable at
    the current sensing accuracy.  The 292 mm axis is never exchanged with a
    short axis, so standing and fallen hypotheses remain distinct.
    """
    symmetries = []
    for permutation in itertools.permutations(range(3)):
        if np.max(
            np.abs(BLOCK_DIMS[list(permutation)] - BLOCK_DIMS)
        ) > float(axis_tolerance_m):
            continue
        basis = np.eye(3)[:, permutation]
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            symmetry = basis @ np.diag(signs)
            if np.linalg.det(symmetry) > 0.5:
                symmetries.append(symmetry)
    return tuple(symmetries)


CUBOID_SYMMETRIES = cuboid_symmetries()


def _rotation_angle(rotation):
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.acos(cosine))


def align_cuboid_rotation(rotation, reference):
    """Choose the symmetry-equivalent block rotation nearest ``reference``."""
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    reference = np.asarray(reference, dtype=np.float64).reshape(3, 3)
    alternatives = [rotation @ symmetry for symmetry in CUBOID_SYMMETRIES]
    index, aligned = min(
        enumerate(alternatives),
        key=lambda item: _rotation_angle(reference.T @ item[1]),
    )
    return aligned, int(index)


def _clip_bbox(bbox, shape, inset=0.0):
    height, width = shape[:2]
    x1, y1, x2, y2 = np.asarray(bbox, dtype=np.float64)
    dx = (x2 - x1) * inset
    dy = (y2 - y1) * inset
    x1 = int(np.clip(round(x1 + dx), 0, width - 1))
    y1 = int(np.clip(round(y1 + dy), 0, height - 1))
    x2 = int(np.clip(round(x2 - dx), x1 + 1, width))
    y2 = int(np.clip(round(y2 - dy), y1 + 1, height))
    return x1, y1, x2, y2


def deproject_mask(depth, camera_matrix, mask):
    """Back-project selected valid pixels into optical XYZ."""
    matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    valid = (
        np.asarray(mask, dtype=bool)
        & np.isfinite(depth)
        & (depth >= 0.35)
        & (depth <= 6.0)
    )
    rows, columns = np.nonzero(valid)
    ranges = depth[rows, columns].astype(np.float64)
    points = np.column_stack((
        (columns - matrix[0, 2]) * ranges / matrix[0, 0],
        (rows - matrix[1, 2]) * ranges / matrix[1, 1],
        ranges,
    ))
    return points, np.column_stack((columns, rows))


def _base_roi(depth, bbox, inset=0.04):
    mask = np.zeros(depth.shape, dtype=bool)
    x1, y1, x2, y2 = _clip_bbox(bbox, depth.shape, inset)
    mask[y1:y2, x1:x2] = True
    return mask


def _depth_groups(values, maximum_gap=0.035, minimum=12):
    values = np.sort(np.asarray(values, dtype=np.float64))
    if not len(values):
        return []
    boundaries = np.nonzero(np.diff(values) > maximum_gap)[0] + 1
    groups = np.split(values, boundaries)
    return [group for group in groups if len(group) >= minimum]


def extract_depth(
    depth,
    camera_matrix,
    bbox,
    method,
    instance_mask=None,
    band=0.030,
):
    """Isolate candidate points using one explicitly named depth method."""
    roi = _base_roi(depth, bbox)
    valid_roi = roi & np.isfinite(depth) & (depth >= 0.35) & (depth <= 6.0)
    values = depth[valid_roi]
    selected = np.zeros(depth.shape, dtype=bool)
    cluster_count = 0
    purity = 0.0
    median = math.nan

    if method == "center":
        x1, y1, x2, y2 = _clip_bbox(bbox, depth.shape)
        centre_x = (x1 + x2) // 2
        centre_y = (y1 + y2) // 2
        radius = max(2, int(round(min(x2 - x1, y2 - y1) * 0.10)))
        patch = np.zeros(depth.shape, dtype=bool)
        patch[
            max(0, centre_y - radius):centre_y + radius + 1,
            max(0, centre_x - radius):centre_x + radius + 1,
        ] = True
        patch &= valid_roi
        if patch.any():
            median = float(np.median(depth[patch]))
            selected = patch & (np.abs(depth - median) <= band)
            purity = float(selected.sum() / max(1, patch.sum()))
    elif method == "bbox_median":
        if len(values):
            median = float(np.median(values))
            selected = valid_roi & (np.abs(depth - median) <= band)
            purity = float(selected.sum() / max(1, valid_roi.sum()))
    elif method == "histogram":
        if len(values):
            low, high = np.percentile(values, (1, 99))
            bins = np.arange(low, high + 0.025, 0.025)
            if len(bins) < 2:
                bins = np.array([low - 0.0125, high + 0.0125])
            counts, edges = np.histogram(values, bins=bins)
            score = counts / np.sqrt(np.maximum(edges[:-1], 0.25))
            best = int(np.argmax(score))
            median = float(np.median(values[
                (values >= edges[best]) & (values <= edges[best + 1])
            ]))
            selected = valid_roi & (np.abs(depth - median) <= max(band, 0.025))
            purity = float(selected.sum() / max(1, valid_roi.sum()))
            cluster_count = int((counts >= max(8, counts.max() * 0.20)).sum())
    elif method == "dbscan_1d":
        groups = _depth_groups(values)
        cluster_count = len(groups)
        if groups:
            maximum = max(len(group) for group in groups)
            viable = [group for group in groups if len(group) >= 0.18 * maximum]
            group = min(viable, key=lambda item: float(np.median(item)))
            median = float(np.median(group))
            spread = max(band, 2.5 * float(np.median(np.abs(group - median))))
            selected = valid_roi & (np.abs(depth - median) <= spread)
            purity = float(selected.sum() / max(1, valid_roi.sum()))
    elif method == "segmentation":
        if instance_mask is not None:
            selected = valid_roi & np.asarray(instance_mask, dtype=bool)
            if selected.any():
                raw = depth[selected]
                median = float(np.median(raw))
                deviation = float(np.median(np.abs(raw - median)))
                selected &= np.abs(depth - median) <= max(band, 3.5 * deviation)
                purity = float(selected.sum() / max(1, valid_roi.sum()))
    elif method == "hybrid":
        histogram = extract_depth(
            depth, camera_matrix, bbox, "histogram", instance_mask, band
        )
        if histogram.purity >= 0.45 and histogram.cluster_count <= 2:
            histogram.source = "hybrid_detection"
            return histogram
        segmented = extract_depth(
            depth, camera_matrix, bbox, "segmentation", instance_mask, band
        )
        segmented.source = "hybrid_segmentation"
        return segmented
    else:
        raise ValueError(f"unknown depth method: {method}")

    selected = cv2.morphologyEx(
        selected.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
    ).astype(bool)
    points, pixels = deproject_mask(depth, camera_matrix, selected)
    return PointObservation(
        points_camera=points,
        pixels=pixels,
        mask=selected,
        median_depth=median,
        purity=purity,
        cluster_count=cluster_count,
        source=method,
    )


def transform_points(points, transform_camera_stone):
    """Transform optical-frame points into the observed stone frame."""
    inverse = np.linalg.inv(transform_camera_stone)
    return (inverse[:3, :3] @ points.T).T + inverse[:3, 3]


def _pose(
    center_camera,
    rotation_camera,
    transform_camera_stone,
    method,
    residual,
    count,
    confidence,
    *,
    face_support_counts=(0, 0, 0),
    visible_spans_m=None,
    observable_axes=(False, False, False),
    absolute_anchor=False,
    prior_constrained_axes=(False, False, False),
    symmetry_index=0,
):
    transform_camera = np.eye(4)
    transform_camera[:3, :3] = rotation_camera
    transform_camera[:3, 3] = center_camera
    transform_stone = np.linalg.inv(transform_camera_stone) @ transform_camera
    footprint = cuboid_footprint(transform_stone, BLOCK_DIMS)
    if visible_spans_m is None:
        visible_spans_m = np.zeros(3, dtype=np.float64)
    return PoseEstimate(
        transform_camera,
        transform_stone,
        BLOCK_DIMS.copy(),
        float(residual),
        int(count),
        method,
        float(confidence),
        footprint,
        tuple(int(value) for value in face_support_counts),
        np.asarray(visible_spans_m, dtype=np.float64).copy(),
        tuple(bool(value) for value in observable_axes),
        bool(absolute_anchor),
        tuple(bool(value) for value in prior_constrained_axes),
        int(symmetry_index),
    )


def estimate_pose(
    observation,
    transform_camera_stone,
    method,
    seed=0,
    prior_transform_camera=None,
):
    """Estimate a block centre or known-size cuboid from isolated points."""
    points = observation.points_camera
    if len(points) < 4:
        return None
    if len(points) > 1200:
        indices = np.linspace(0, len(points) - 1, 1200).astype(int)
        points = points[indices]
    identity = transform_camera_stone[:3, :3]
    if method == "depth_center":
        centre = np.median(points, axis=0)
        residual = np.median(np.linalg.norm(points - centre, axis=1))
        return _pose(
            centre, identity, transform_camera_stone, method, residual,
            len(points), observation.purity
        )
    if method == "aabb":
        low, high = np.percentile(points, (2, 98), axis=0)
        centre = (low + high) / 2.0
        residual = np.linalg.norm((high - low) - BLOCK_DIMS)
        return _pose(
            centre, identity, transform_camera_stone, method, residual,
            len(points), math.exp(-residual / 0.35)
        )
    if method in ("pca", "obb"):
        centre = np.median(points, axis=0)
        covariance = np.cov((points - centre).T)
        values, vectors = np.linalg.eigh(covariance)
        rotation = vectors[:, np.argsort(values)[::-1]]
        if np.linalg.det(rotation) < 0:
            rotation[:, -1] *= -1
        local = (rotation.T @ (points - centre).T).T
        low, high = np.percentile(local, (2, 98), axis=0)
        centre += rotation @ ((low + high) / 2.0)
        extents = high - low
        target = np.sort(BLOCK_DIMS)[::-1]
        residual = np.linalg.norm(np.sort(extents)[::-1] - target)
        return _pose(
            centre, rotation, transform_camera_stone, method, residual,
            len(points), math.exp(-residual / 0.25)
        )
    if method in ("plane_cuboid", "ransac_cuboid", "known_cuboid_fit"):
        return _known_cuboid(
            points,
            transform_camera_stone,
            seed,
            method,
            prior_transform_camera=prior_transform_camera,
        )
    raise ValueError(f"unknown pose method: {method}")


def _order_quad(points):
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    result = np.empty((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    result[0] = points[np.argmin(sums)]
    result[2] = points[np.argmax(sums)]
    result[1] = points[np.argmin(differences)]
    result[3] = points[np.argmax(differences)]
    return result


def estimate_pnp(image, bbox, camera_matrix, transform_camera_stone,
                 depth_estimate=None, fuse_depth=False):
    """Try white-face quadrilaterals, known face sizes and planar IPPE."""
    x1, y1, x2, y2 = _clip_bbox(bbox, image.shape)
    crop = image[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    light = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[:, :, 0]
    white = ((hsv[:, :, 1] <= 75) & (light >= 55)).astype(np.uint8) * 255
    white = cv2.morphologyEx(
        white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    contours, _ = cv2.findContours(
        white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    quads = []
    crop_area = max(1, crop.shape[0] * crop.shape[1])
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < 0.08 * crop_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
        if len(polygon) == 4:
            quad = _order_quad(polygon[:, 0, :])
        else:
            quad = _order_quad(cv2.boxPoints(cv2.minAreaRect(contour)))
        quad += np.array([x1, y1], dtype=np.float32)
        quads.append((area, quad))
    if not quads:
        return None
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    best = None
    for _, quad in sorted(quads, key=lambda item: item[0], reverse=True)[:4]:
        for normal_axis in range(3):
            face_axes = [axis for axis in range(3) if axis != normal_axis]
            width = BLOCK_DIMS[face_axes[0]]
            height = BLOCK_DIMS[face_axes[1]]
            object_points = np.array([
                [-width / 2, -height / 2, 0.0],
                [width / 2, -height / 2, 0.0],
                [width / 2, height / 2, 0.0],
                [-width / 2, height / 2, 0.0],
            ])
            okay, rotations, translations, errors = cv2.solvePnPGeneric(
                object_points,
                quad.astype(np.float64),
                camera_matrix,
                np.zeros(5),
                flags=cv2.SOLVEPNP_IPPE,
            )
            if not okay:
                continue
            for rotation_vector, translation, error in zip(
                rotations, translations, errors
            ):
                face_rotation = cv2.Rodrigues(rotation_vector)[0]
                face_centre = translation.reshape(3)
                if not 0.35 <= face_centre[2] <= 6.0:
                    continue
                outward = face_rotation[:, 2]
                if outward @ face_centre > 0:
                    outward = -outward
                rotation = np.zeros((3, 3))
                rotation[:, face_axes[0]] = face_rotation[:, 0]
                rotation[:, face_axes[1]] = face_rotation[:, 1]
                rotation[:, normal_axis] = -outward
                left, _, right = np.linalg.svd(rotation)
                rotation = left @ right
                centre = face_centre - outward * BLOCK_DIMS[normal_axis] / 2
                depth_disagreement = 0.0
                if depth_estimate is not None:
                    depth_disagreement = abs(
                        centre[2] - depth_estimate.transform_camera[2, 3]
                    )
                    if fuse_depth:
                        if depth_disagreement > 0.18:
                            continue
                        centre = (
                            0.35 * centre
                            + 0.65 * depth_estimate.transform_camera[:3, 3]
                        )
                reprojection = float(np.asarray(error).reshape(-1)[0])
                score = reprojection + 10.0 * depth_disagreement
                if best is None or score < best[0]:
                    best = (score, centre, rotation, reprojection)
    if best is None:
        return None
    score, centre, rotation, reprojection = best
    method = "pnp_depth" if fuse_depth else "pnp"
    return _pose(
        centre,
        rotation,
        transform_camera_stone,
        method,
        reprojection / max(1.0, camera_matrix[0, 0]),
        4,
        math.exp(-score / 8.0),
    )


def _fit_plane(points, seed, tolerance=0.012):
    if len(points) < 30:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(120):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        offset = float(normal @ sample[0])
        inliers = np.abs(points @ normal - offset) <= tolerance
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < 20:
        return None
    face = points[best]
    centre = face.mean(axis=0)
    _, _, vectors = np.linalg.svd(face - centre, full_matrices=False)
    normal = vectors[-1]
    if normal @ centre > 0:
        normal = -normal
    residual = float(np.median(np.abs((face - centre) @ normal)))
    return normal, face, best, residual


def _box_surface_distance(local, half):
    q_values = np.abs(local) - half
    outside = np.linalg.norm(np.maximum(q_values, 0.0), axis=1)
    inside = np.minimum(np.max(q_values, axis=1), 0.0)
    return np.abs(outside + inside)


def _cuboid_observability(local, supported, full_span_ratio=0.86):
    """Describe which block-centre axes are independently observed.

    A partial single plane fixes only its normal coordinate.  Its two tangent
    coordinates become observable only when the points span the corresponding
    known outer edges.  Two perpendicular planes still leave their shared
    edge direction free, so that last coordinate also needs sufficient span.
    """
    local = np.asarray(local, dtype=np.float64)
    supported = np.asarray(supported, dtype=bool).reshape(-1)
    if local.ndim != 2 or local.shape[1] != 3 or len(local) != len(supported):
        raise ValueError("local and supported must be matching Nx3/N arrays")
    selected = local[supported]
    if not len(selected):
        return (
            (0, 0, 0),
            np.zeros(3, dtype=np.float64),
            (False, False, False),
            False,
        )

    half = BLOCK_DIMS / 2.0
    face_distances = np.abs(np.abs(selected) - half)
    surface_axes = np.argmin(face_distances, axis=1)
    counts = np.bincount(surface_axes, minlength=3).astype(int)
    low, high = np.percentile(selected, (2, 98), axis=0)
    spans = np.maximum(0.0, high - low)
    minimum_face_points = max(12, int(0.12 * len(selected)))
    observed_faces = counts >= minimum_face_points

    # A supported face fixes only its normal coordinate.  Even two
    # perpendicular faces leave their intersection-line coordinate free; that
    # final axis becomes absolute only when the visible points reach both
    # known outer edges.  This is the same observability rule used to avoid
    # feeding a stone-wall prior back as new information.
    observable = observed_faces.copy()
    for axis in range(3):
        if not observable[axis]:
            observable[axis] = bool(
                spans[axis]
                >= float(full_span_ratio) * BLOCK_DIMS[axis]
            )

    # Points substantially wider than the known solid indicate a merged mask
    # or another foreground surface; never promote that fit to an anchor.
    span_sane = bool(np.all(spans <= BLOCK_DIMS + 0.055))
    absolute_anchor = bool(np.all(observable) and span_sane)
    return (
        tuple(int(value) for value in counts),
        spans.astype(np.float64),
        tuple(bool(value) for value in observable),
        absolute_anchor,
    )


def _apply_unobservable_prior_translation(
    centre,
    rotation,
    observable_axes,
    prior_transform_camera,
):
    """Keep only unobserved local translation coordinates from a prior."""
    centre = np.asarray(centre, dtype=np.float64).reshape(3).copy()
    constrained = np.zeros(3, dtype=bool)
    if prior_transform_camera is None:
        return centre, tuple(bool(value) for value in constrained)
    prior = np.asarray(prior_transform_camera, dtype=np.float64).reshape(4, 4)
    observable = np.asarray(observable_axes, dtype=bool).reshape(3)
    delta_local = rotation.T @ (prior[:3, 3] - centre)
    constrained = ~observable
    centre += rotation @ np.where(constrained, delta_local, 0.0)
    return centre, tuple(bool(value) for value in constrained)


def _known_cuboid(
    points,
    transform_camera_stone,
    seed,
    method,
    prior_transform_camera=None,
):
    plane = _fit_plane(points, seed)
    if plane is None:
        return None
    outward, face, inliers, plane_residual = plane
    face_centre = np.median(face, axis=0)
    _, _, vectors = np.linalg.svd(face - face_centre, full_matrices=False)
    tangents = vectors[:2].T
    candidates = []
    for normal_axis in range(3):
        tangent_axes = [axis for axis in range(3) if axis != normal_axis]
        for swapped in (False, True):
            ordered_tangents = tangents[:, ::-1] if swapped else tangents
            rotation = np.zeros((3, 3))
            rotation[:, normal_axis] = -outward
            rotation[:, tangent_axes[0]] = ordered_tangents[:, 0]
            rotation[:, tangent_axes[1]] = ordered_tangents[:, 1]
            left, _, right = np.linalg.svd(rotation)
            rotation = left @ right
            if np.linalg.det(rotation) < 0:
                rotation[:, tangent_axes[1]] *= -1
            centre = face_centre - outward * BLOCK_DIMS[normal_axis] / 2.0
            candidates.append((centre, rotation))

    # Score all discrete face/axis hypotheses cheaply, then refine only the
    # two most plausible ones. Refining every symmetry-equivalent hypothesis
    # gave the same answer but multiplied offline run time by roughly six.
    initial_scores = []
    half = BLOCK_DIMS / 2.0
    prior_rotation = None
    if prior_transform_camera is not None:
        prior_rotation = np.asarray(
            prior_transform_camera, dtype=np.float64
        ).reshape(4, 4)[:3, :3]
    for initial_centre, initial_rotation in candidates:
        if prior_rotation is not None:
            initial_rotation, _ = align_cuboid_rotation(
                initial_rotation, prior_rotation
            )
        initial_local = (
            initial_rotation.T @ (points - initial_centre).T
        ).T
        initial_distance = _box_surface_distance(initial_local, half)
        _, _, _, initial_anchor = _cuboid_observability(
            initial_local, initial_distance <= 0.025
        )
        prior_rotation_penalty = 0.0
        if prior_rotation is not None:
            prior_rotation_penalty = 0.002 * _rotation_angle(
                prior_rotation.T @ initial_rotation
            )
        initial_scores.append((
            float(np.median(initial_distance))
            + 0.05 * (1.0 - float((initial_distance <= 0.025).mean()))
            + prior_rotation_penalty,
            # With one complete 218.5 x 210 mm face, pure surface distance is
            # tied across several normal-axis hypotheses.  Prefer the one whose
            # two observed outer spans match its known tangent dimensions; the
            # bonus is deliberately small so partial faces still follow data.
            -0.0005 if initial_anchor else 0.0,
            initial_centre,
            initial_rotation,
        ))

    best = None
    for _, _, initial_centre, initial_rotation in sorted(
        initial_scores, key=lambda item: item[0] + item[1]
    )[:2]:
        def residuals(parameters):
            centre = parameters[:3]
            delta = Rotation.from_rotvec(parameters[3:]).as_matrix()
            rotation = delta @ initial_rotation
            local = (rotation.T @ (points - centre).T).T
            surface = _box_surface_distance(local, half)
            centre_prior = (centre - initial_centre) * 0.08
            rotation_prior = parameters[3:] * 0.004
            return np.concatenate((surface, centre_prior, rotation_prior))

        optimized = least_squares(
            residuals,
            np.r_[initial_centre, np.zeros(3)],
            loss="soft_l1",
            f_scale=0.010,
            max_nfev=35,
        )
        centre = optimized.x[:3]
        rotation = (
            Rotation.from_rotvec(optimized.x[3:]).as_matrix()
            @ initial_rotation
        )
        local = (rotation.T @ (points - centre).T).T
        distances = _box_surface_distance(local, half)
        supported = distances <= 0.025
        score = float(np.median(distances))
        score += 0.05 * (1.0 - float(supported.mean()))
        selection_score = score
        _, _, _, candidate_anchor = _cuboid_observability(local, supported)
        if candidate_anchor:
            selection_score -= 0.0005
        if prior_rotation is not None:
            aligned, _ = align_cuboid_rotation(rotation, prior_rotation)
            selection_score += 0.002 * _rotation_angle(
                prior_rotation.T @ aligned
            )
        if best is None or selection_score < best[0]:
            best = (
                selection_score, centre, rotation, distances, supported
            )
    _, centre, rotation, distances, supported = best
    symmetry_index = 0
    if prior_rotation is not None:
        rotation, symmetry_index = align_cuboid_rotation(
            rotation, prior_rotation
        )
        local = (rotation.T @ (points - centre).T).T
        distances = _box_surface_distance(local, half)
        supported = distances <= 0.025
    else:
        local = (rotation.T @ (points - centre).T).T
    (
        face_support_counts,
        visible_spans_m,
        observable_axes,
        absolute_anchor,
    ) = _cuboid_observability(local, supported)
    centre, prior_constrained_axes = _apply_unobservable_prior_translation(
        centre,
        rotation,
        observable_axes,
        prior_transform_camera,
    )
    final_local = (rotation.T @ (points - centre).T).T
    final_distances = _box_surface_distance(final_local, half)
    final_supported = final_distances <= 0.025
    confidence = math.exp(-float(np.median(final_distances)) / 0.025)
    confidence *= float(final_supported.mean())
    if method == "plane_cuboid":
        confidence *= math.exp(-plane_residual / 0.015)
    return _pose(
        centre,
        rotation,
        transform_camera_stone,
        method,
        np.median(final_distances),
        len(points),
        confidence,
        face_support_counts=face_support_counts,
        visible_spans_m=visible_spans_m,
        observable_axes=observable_axes,
        absolute_anchor=absolute_anchor,
        prior_constrained_axes=prior_constrained_axes,
        symmetry_index=symmetry_index,
    )


def cuboid_footprint(transform_stone, dimensions):
    """Return the convex XY projection of all eight known cuboid vertices."""
    half = np.asarray(dimensions) / 2.0
    corners = np.array([
        [x, y, z]
        for x, y, z in itertools.product(
            (-half[0], half[0]),
            (-half[1], half[1]),
            (-half[2], half[2]),
        )
    ])
    points = (
        (transform_stone[:3, :3] @ corners.T).T
        + transform_stone[:3, 3]
    )
    return cv2.convexHull(points[:, :2].astype(np.float32)).reshape(-1, 2)


def polygon_relation(footprint, uncertainty=0.0):
    """Classify a footprint against the infinite 600 mm stone prism."""
    footprint = np.asarray(footprint, dtype=np.float32)
    contracted_half = STONE_HALF - uncertainty
    expanded_half = STONE_HALF + uncertainty
    if contracted_half <= 0 or len(footprint) < 3:
        return "AMBIGUOUS"
    contracted = np.array([
        [-contracted_half, -contracted_half],
        [contracted_half, -contracted_half],
        [contracted_half, contracted_half],
        [-contracted_half, contracted_half],
    ], dtype=np.float32)
    expanded = np.array([
        [-expanded_half, -expanded_half],
        [expanded_half, -expanded_half],
        [expanded_half, expanded_half],
        [-expanded_half, expanded_half],
    ], dtype=np.float32)
    if convex_polygons_intersect(footprint, contracted):
        return "CLEAR_REMAINING"
    if not convex_polygons_intersect(footprint, expanded):
        return "CLEAR_FALLEN"
    return "AMBIGUOUS"


def classify_state(estimate, observation, method, uncertainty):
    """Apply one baseline or complete-cuboid three-state rule."""
    if estimate is None:
        return "AMBIGUOUS"
    if method == "center":
        centre = estimate.transform_stone[:2, 3]
        if np.all(np.abs(centre) <= STONE_HALF - uncertainty):
            return "CLEAR_REMAINING"
        if np.any(np.abs(centre) >= STONE_HALF + uncertainty):
            return "CLEAR_FALLEN"
        return "AMBIGUOUS"
    if method == "points":
        points_stone = transform_points(
            observation.points_camera,
            estimate.transform_camera @ np.linalg.inv(estimate.transform_stone),
        )
        if len(points_stone) < 3:
            return "AMBIGUOUS"
        hull = cv2.convexHull(points_stone[:, :2].astype(np.float32)).reshape(-1, 2)
        return polygon_relation(hull, uncertainty)
    if method == "cuboid":
        return polygon_relation(estimate.footprint, uncertainty)
    raise ValueError(method)


def bbox_iou(first, second):
    """Return intersection over union of two xyxy rectangles."""
    first = np.asarray(first)
    second = np.asarray(second)
    low = np.maximum(first[:2], second[:2])
    high = np.minimum(first[2:], second[2:])
    intersection = float(np.prod(np.maximum(0.0, high - low)))
    area_first = float(np.prod(np.maximum(0.0, first[2:] - first[:2])))
    area_second = float(np.prod(np.maximum(0.0, second[2:] - second[:2])))
    return intersection / max(1e-9, area_first + area_second - intersection)
