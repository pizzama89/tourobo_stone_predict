"""Load synchronized RGB-D recordings and evaluation-only block truth."""

from dataclasses import dataclass
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


BLOCK_DIMS = np.array([0.2185, 0.210, 0.292], dtype=np.float64)
STONE_TOP_WORLD = np.array([10.7, 2.5, 0.199], dtype=np.float64)
CAMERA_FORWARD_OFFSET = 0.315


@dataclass
class Camera:
    """Pinhole model from recorded CameraInfo."""

    matrix: np.ndarray
    distortion: np.ndarray
    width: int
    height: int


@dataclass
class Frame:
    """One source RGB image, metric Depth image and metadata row."""

    index: int
    rgb: np.ndarray
    depth: np.ndarray
    row: dict


@dataclass
class TruthBlock:
    """Evaluation-only cuboid pose in camera and stone coordinates."""

    block_id: int
    class_id: int
    transform_camera: np.ndarray
    transform_stone: np.ndarray
    dimensions: np.ndarray
    state: str


def _source_video_indices(rows, fps):
    first_stamp = int(rows[0]["rgb_stamp_ns"])
    written = 0
    indices = []
    for row in rows:
        desired = int(round(
            (int(row["rgb_stamp_ns"]) - first_stamp) * fps / 1e9
        )) + 1
        written += max(1, desired - written)
        indices.append(written - 1)
    return indices


def load_dataset(path, maximum_frames=0):
    """Load source-frame-aligned BGR and lossless millimetre Depth."""
    path = Path(path)
    with (path / "frames.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if maximum_frames:
        rows = rows[:maximum_frames]
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    info = metadata["camera_info"]
    camera = Camera(
        np.asarray(info["k"], dtype=np.float64).reshape(3, 3),
        np.asarray(info["d"], dtype=np.float64),
        int(info["width"]),
        int(info["height"]),
    )
    video_indices = _source_video_indices(rows, float(metadata["video"]["fps"]))
    requested = {video_index: source for source, video_index in enumerate(video_indices)}
    images = [None] * len(rows)
    capture = cv2.VideoCapture(str(path / "front_rgb.mp4"))
    video_index = 0
    while capture.isOpened() and requested:
        okay, image = capture.read()
        if not okay:
            break
        if video_index in requested:
            images[requested.pop(video_index)] = image.copy()
        video_index += 1
    capture.release()
    if requested or any(image is None for image in images):
        raise RuntimeError(f"failed to map source RGB frames in {path}")
    frames = []
    for index, (row, image) in enumerate(zip(rows, images)):
        depth_mm = cv2.imread(
            str(path / "metric_depth_16UC1" / f"{index:06d}.png"),
            cv2.IMREAD_UNCHANGED,
        )
        if depth_mm is None or depth_mm.dtype != np.uint16:
            raise RuntimeError(f"missing metric Depth frame {index} in {path}")
        depth = depth_mm.astype(np.float32) / 1000.0
        depth[depth_mm == 0] = np.nan
        frames.append(Frame(index, image, depth, row))
    return frames, metadata, camera


def _ground_basis(up):
    forward = np.array([0.0, 0.0, 1.0])
    forward -= up * float(up @ forward)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return right, np.cross(up, right)


def truth_camera_stone(row, floor):
    """Construct evaluation GT unavailable to the tested algorithms."""
    up, floor_offset = floor[:2]
    right, forward = _ground_basis(up)
    robot_x = float(row["odom_x_m"])
    robot_y = float(row["odom_y_m"])
    yaw = float(row["odom_yaw_rad"])
    cosine, sine = math.cos(yaw), math.sin(yaw)
    camera_xy = np.array([
        robot_x + CAMERA_FORWARD_OFFSET * cosine,
        robot_y + CAMERA_FORWARD_OFFSET * sine,
    ])
    delta = STONE_TOP_WORLD[:2] - camera_xy
    body_right_world = np.array([sine, -cosine])
    body_forward_world = np.array([cosine, sine])
    translation = (
        right * float(delta @ body_right_world)
        + forward * float(delta @ body_forward_world)
        + up * (STONE_TOP_WORLD[2] - floor_offset)
    )
    stone_x = cosine * right - sine * forward
    stone_y = sine * right + cosine * forward
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((stone_x, stone_y, up))
    transform[:3, 3] = translation
    return transform


def default_stack_truth(transform_camera_stone):
    """Return the five unchanged SDF blocks for legacy recordings."""
    world_from_stone = np.array([
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    world_from_block = np.diag([-1.0, -1.0, 1.0])
    stone_from_block = world_from_stone.T @ world_from_block
    blocks = []
    for index in range(5):
        transform_stone = np.eye(4)
        transform_stone[:3, :3] = stone_from_block
        transform_stone[:3, 3] = (0.0, 0.0, 0.146 + 0.292 * index)
        blocks.append(TruthBlock(
            block_id=index + 1,
            class_id=0,
            transform_camera=transform_camera_stone @ transform_stone,
            transform_stone=transform_stone,
            dimensions=BLOCK_DIMS.copy(),
            state="REMAINING",
        ))
    return blocks


def _quaternion_matrix(x_value, y_value, z_value, w_value):
    quaternion = np.array([x_value, y_value, z_value, w_value], dtype=np.float64)
    quaternion /= max(1e-12, np.linalg.norm(quaternion))
    x_value, y_value, z_value, w_value = quaternion
    return np.array([
        [
            1 - 2 * (y_value * y_value + z_value * z_value),
            2 * (x_value * y_value - z_value * w_value),
            2 * (x_value * z_value + y_value * w_value),
        ],
        [
            2 * (x_value * y_value + z_value * w_value),
            1 - 2 * (x_value * x_value + z_value * z_value),
            2 * (y_value * z_value - x_value * w_value),
        ],
        [
            2 * (x_value * z_value - y_value * w_value),
            2 * (y_value * z_value + x_value * w_value),
            1 - 2 * (x_value * x_value + y_value * y_value),
        ],
    ])


def _truth_state(transform_stone):
    corners = block_corners(transform_stone)
    footprint = cv2.convexHull(corners[:, :2].astype(np.float32)).reshape(-1, 2)
    stone = np.array([
        [-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]
    ], dtype=np.float32)
    return "REMAINING" if convex_polygons_intersect(footprint, stone) else "FALLEN"


def convex_polygons_intersect(first, second, tolerance=1e-7):
    """Robustly test two convex polygons, including edge-only contact.

    OpenCV's area routine can return zero for otherwise valid hulls which
    contain almost-duplicate vertices.  The state definition needs contact,
    not an accurately integrated overlap area, so use point and edge tests.
    """
    first = cv2.convexHull(
        np.asarray(first, dtype=np.float32).reshape(-1, 2)
    ).reshape(-1, 2)
    second = cv2.convexHull(
        np.asarray(second, dtype=np.float32).reshape(-1, 2)
    ).reshape(-1, 2)
    if len(first) < 3 or len(second) < 3:
        return False
    if any(
        cv2.pointPolygonTest(second, tuple(map(float, point)), False) >= 0
        for point in first
    ):
        return True
    if any(
        cv2.pointPolygonTest(first, tuple(map(float, point)), False) >= 0
        for point in second
    ):
        return True

    def orientation(start, end, point):
        return float(np.cross(end - start, point - start))

    def edges(polygon):
        return zip(polygon, np.roll(polygon, -1, axis=0))

    for first_start, first_end in edges(first):
        for second_start, second_end in edges(second):
            a = orientation(first_start, first_end, second_start)
            b = orientation(first_start, first_end, second_end)
            c = orientation(second_start, second_end, first_start)
            d = orientation(second_start, second_end, first_end)
            if (
                min(a, b) <= tolerance and max(a, b) >= -tolerance
                and min(c, d) <= tolerance and max(c, d) >= -tolerance
            ):
                return True
    return False


def frame_truth(frame, transform_camera_stone):
    """Prefer recorded Gazebo poses, otherwise use the unchanged SDF stack."""
    encoded = frame.row.get("block_ground_truth_json", "")
    if not encoded:
        return default_stack_truth(transform_camera_stone)
    poses = json.loads(encoded)
    if not poses:
        return default_stack_truth(transform_camera_stone)
    world_from_stone = np.eye(4)
    world_from_stone[:3, :3] = np.array([
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    world_from_stone[:3, 3] = STONE_TOP_WORLD
    stone_from_world = np.linalg.inv(world_from_stone)
    blocks = []
    for name, values in sorted(poses.items()):
        if len(values) != 7:
            continue
        world_from_block = np.eye(4)
        world_from_block[:3, :3] = _quaternion_matrix(*values[3:])
        world_from_block[:3, 3] = values[:3]
        stone_from_block = stone_from_world @ world_from_block
        suffix = name.rsplit("_", 1)[-1]
        block_id = int(suffix) if suffix.isdigit() else len(blocks) + 1
        # The opponent castle on red_field uses the blue visual/model class.
        class_id = 0 if "red_field" in name else 1
        blocks.append(TruthBlock(
            block_id,
            class_id,
            transform_camera_stone @ stone_from_block,
            stone_from_block,
            BLOCK_DIMS.copy(),
            _truth_state(stone_from_block),
        ))
    return blocks or default_stack_truth(transform_camera_stone)


def block_corners(transform, dimensions=BLOCK_DIMS):
    """Return eight camera- or stone-frame cuboid vertices."""
    half = np.asarray(dimensions, dtype=np.float64) / 2.0
    local = np.array([
        [x, y, z]
        for z in (-half[2], half[2])
        for y in (-half[1], half[1])
        for x in (-half[0], half[0])
    ])
    return (transform[:3, :3] @ local.T).T + transform[:3, 3]


def project(points_camera, camera):
    """Project optical-frame points to pixels."""
    points = np.asarray(points_camera)
    result = np.full((len(points), 2), np.nan)
    valid = points[:, 2] > 0.05
    result[valid, 0] = (
        camera.matrix[0, 0] * points[valid, 0] / points[valid, 2]
        + camera.matrix[0, 2]
    )
    result[valid, 1] = (
        camera.matrix[1, 1] * points[valid, 1] / points[valid, 2]
        + camera.matrix[1, 2]
    )
    return result


def truth_bbox(block, camera):
    """Return the projected GT cuboid's clipped axis-aligned rectangle."""
    pixels = project(block_corners(block.transform_camera), camera)
    if not np.isfinite(pixels).all():
        return None
    low = pixels.min(axis=0)
    high = pixels.max(axis=0)
    low = np.maximum(low, (0.0, 0.0))
    high = np.minimum(high, (camera.width - 1.0, camera.height - 1.0))
    return np.array([low[0], low[1], high[0], high[1]])
