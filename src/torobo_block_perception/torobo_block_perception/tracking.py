"""Small-N 2D/3D/Hungarian/Kalman trackers for at most five blocks."""

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import bbox_iou


@dataclass
class TrackDetection:
    """Per-frame data used by all association variants."""

    detection_index: int
    class_id: int
    bbox: np.ndarray
    position_stone: np.ndarray
    confidence: float


@dataclass
class Track:
    """Persistent state with optional constant-velocity Kalman covariance."""

    track_id: int
    class_id: int
    bbox: np.ndarray
    state: np.ndarray
    covariance: np.ndarray
    confidence: float
    age: int = 1
    hits: int = 1
    misses: int = 0
    history: list = field(default_factory=list)

    @property
    def position(self):
        return self.state[:3]


class MultiObjectTracker:
    """Compare IoU, nearest-3D, Hungarian, Kalman and dual-model tracking."""

    def __init__(
        self,
        mode,
        maximum_misses=5,
        gate_m=0.45,
        iou_weight=0.30,
        distance_gate_iou_override=0.0,
        distance_gate_iou_override_max_m=0.45,
    ):
        if mode not in {"iou", "nearest_3d", "hungarian", "kalman", "imm"}:
            raise ValueError(mode)
        self.mode = mode
        self.maximum_misses = int(maximum_misses)
        self.gate_m = float(gate_m)
        self.iou_weight = float(iou_weight)
        self.distance_gate_iou_override = float(distance_gate_iou_override)
        self.distance_gate_iou_override_max_m = float(
            distance_gate_iou_override_max_m
        )
        self.tracks = []
        self.next_id = 1

    def _predict(self, dt):
        transition = np.eye(6)
        transition[:3, 3:] = np.eye(3) * dt
        for track in self.tracks:
            if self.mode in {"kalman", "imm"}:
                track.state = transition @ track.state
                moving_noise = 0.08 if self.mode == "imm" else 0.04
                speed = np.linalg.norm(track.state[3:])
                process = 0.004 if speed < 0.08 else moving_noise
                track.covariance = (
                    transition @ track.covariance @ transition.T
                    + np.eye(6) * process * process
                )
            track.age += 1

    def _cost(self, track, detection):
        if track.class_id != detection.class_id:
            return 1e6
        distance = float(np.linalg.norm(track.position - detection.position_stone))
        overlap = bbox_iou(track.bbox, detection.bbox)
        if self.mode == "iou":
            return 1.0 - overlap if overlap >= 0.02 else 1e6
        iou_overrides_distance_gate = (
            self.distance_gate_iou_override > 0.0
            and overlap >= self.distance_gate_iou_override
            and distance <= self.distance_gate_iou_override_max_m
        )
        if distance > self.gate_m and not iou_overrides_distance_gate:
            return 1e6
        if self.mode == "nearest_3d":
            return distance
        return distance / self.gate_m + self.iou_weight * (1.0 - overlap)

    def _update_track(self, track, detection):
        measurement = detection.position_stone
        if self.mode in {"kalman", "imm"}:
            observation = np.zeros((3, 6))
            observation[:, :3] = np.eye(3)
            innovation = measurement - observation @ track.state
            measurement_noise = 0.025 + 0.05 * (1.0 - detection.confidence)
            covariance = np.eye(3) * measurement_noise * measurement_noise
            residual_covariance = (
                observation @ track.covariance @ observation.T + covariance
            )
            gain = (
                track.covariance @ observation.T
                @ np.linalg.inv(residual_covariance)
            )
            track.state += gain @ innovation
            track.covariance = (
                np.eye(6) - gain @ observation
            ) @ track.covariance
            if self.mode == "imm" and np.linalg.norm(innovation) > 0.12:
                track.state[3:] = 0.65 * innovation
        else:
            previous = track.state[:3].copy()
            track.state[:3] = measurement
            track.state[3:] = measurement - previous
        track.bbox = detection.bbox.copy()
        track.confidence = detection.confidence
        track.hits += 1
        track.misses = 0
        track.history.append(measurement.copy())

    def _new_track(self, detection):
        state = np.r_[detection.position_stone, np.zeros(3)]
        track = Track(
            self.next_id,
            detection.class_id,
            detection.bbox.copy(),
            state,
            np.eye(6) * 0.05 * 0.05,
            detection.confidence,
            history=[detection.position_stone.copy()],
        )
        self.next_id += 1
        self.tracks.append(track)

    def update(self, detections, dt=1.0 / 12.0):
        """Associate one frame and return detection-index to track-ID mapping."""
        self._predict(float(dt))
        mapping = {}
        matched_tracks = set()
        matched_detections = set()
        if self.tracks and detections:
            costs = np.array([
                [self._cost(track, detection) for detection in detections]
                for track in self.tracks
            ])
            if self.mode == "nearest_3d":
                pairs = []
                remaining = costs.copy()
                while np.isfinite(remaining).any() and remaining.min() < 1e5:
                    row, column = np.unravel_index(
                        np.argmin(remaining), remaining.shape
                    )
                    pairs.append((row, column))
                    remaining[row, :] = 1e6
                    remaining[:, column] = 1e6
            else:
                rows, columns = linear_sum_assignment(costs)
                pairs = list(zip(rows, columns))
            for row, column in pairs:
                if costs[row, column] >= 1e5:
                    continue
                track = self.tracks[row]
                detection = detections[column]
                self._update_track(track, detection)
                mapping[detection.detection_index] = track.track_id
                matched_tracks.add(row)
                matched_detections.add(column)
        for index, track in enumerate(self.tracks):
            if index not in matched_tracks:
                track.misses += 1
                track.confidence *= 0.82
        self.tracks = [
            track for track in self.tracks
            if track.misses <= self.maximum_misses
        ]
        for index, detection in enumerate(detections):
            if index not in matched_detections:
                self._new_track(detection)
                mapping[detection.detection_index] = self.tracks[-1].track_id
        return mapping

    def remove_track_ids(self, track_ids):
        """Forget physically impossible duplicate hypotheses immediately."""
        rejected = {int(track_id) for track_id in track_ids}
        if rejected:
            self.tracks = [
                track for track in self.tracks
                if track.track_id not in rejected
            ]


def tracking_metrics(assignments):
    """Count ID switches, losses and reacquisitions per GT block."""
    previous = {}
    missing = {}
    switches = 0
    losses = 0
    reacquired = 0
    observations = 0
    for frame in assignments:
        current_ids = set(frame)
        for truth_id, track_id in frame.items():
            observations += 1
            if truth_id in previous and previous[truth_id] != track_id:
                switches += 1
            if missing.get(truth_id, 0) > 0:
                reacquired += 1
            previous[truth_id] = track_id
            missing[truth_id] = 0
        for truth_id in list(previous):
            if truth_id not in current_ids:
                missing[truth_id] = missing.get(truth_id, 0) + 1
                if missing[truth_id] == 1:
                    losses += 1
    return {
        "id_switches": switches,
        "track_losses": losses,
        "reacquisitions": reacquired,
        "tracked_observations": observations,
        "reacquisition_rate": reacquired / max(1, losses),
    }
