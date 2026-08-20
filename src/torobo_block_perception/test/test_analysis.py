"""Regression tests for offline castle-block analysis primitives."""

import math
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from torobo_block_perception.dataset import (
    BLOCK_DIMS,
    Camera,
    _truth_state,
    convex_polygons_intersect,
)
from torobo_block_perception.geometry import bbox_iou, cuboid_footprint, polygon_relation
from torobo_block_perception.occlusion import classify_projected_visibility
from torobo_block_perception.live_node import (
    depth_image_metres,
    prediction_age_fields,
)
from torobo_block_perception.stone_robustness import (
    STONE_ACQUIRING,
    STONE_LOCKED,
    STONE_LOST,
    STONE_OBSERVED,
    STONE_PREDICTED,
    StoneFrameTracker,
    TemporalStoneEstimator,
    build_block_exclusion_mask,
)
from torobo_block_perception.tracking import MultiObjectTracker, TrackDetection
from torobo_block_perception.yolo_torchscript import letterbox
from torobo_block_perception.stone_localizer_core import localize_stone


class GeometryTests(unittest.TestCase):
    def test_convex_intersection_handles_near_duplicate_vertices(self):
        footprint = np.array([
            [0.14600477, 0.26926082],
            [-0.14599523, 0.26927160],
            [-0.14599524, 0.26927160],
            [-0.14600332, 0.05077162],
            [0.14599667, 0.05076083],
            [0.14599669, 0.05076083],
        ], dtype=np.float32)
        stone = np.array([
            [-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]
        ], dtype=np.float32)
        self.assertTrue(convex_polygons_intersect(footprint, stone))

    def test_three_state_margin(self):
        inside = np.array([
            [-0.10, -0.10], [0.10, -0.10], [0.10, 0.10], [-0.10, 0.10]
        ])
        boundary = inside + np.array([0.40, 0.0])
        outside = inside + np.array([0.80, 0.0])
        self.assertEqual(polygon_relation(inside, 0.035), "CLEAR_REMAINING")
        self.assertEqual(polygon_relation(boundary, 0.035), "AMBIGUOUS")
        self.assertEqual(polygon_relation(outside, 0.035), "CLEAR_FALLEN")

    def test_lie_on_stone_is_remaining(self):
        transform = np.eye(4)
        angle = math.pi / 2
        transform[:3, :3] = np.array([
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ])
        transform[:3, 3] = [0.0, 0.16, BLOCK_DIMS[0] / 2]
        self.assertEqual(_truth_state(transform), "REMAINING")
        self.assertGreaterEqual(len(cuboid_footprint(transform, BLOCK_DIMS)), 4)

    def test_bbox_iou(self):
        self.assertAlmostEqual(bbox_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)

    def test_prediction_age_handles_rejected_cold_start_infinity(self):
        self.assertEqual(
            prediction_age_fields(math.inf, 0.25, False),
            (None, None),
        )
        self.assertEqual(
            prediction_age_fields(0.51, 0.25, False),
            (3, 0.51),
        )
        self.assertEqual(
            prediction_age_fields(math.inf, 0.25, True),
            (0, 0.0),
        )

    def test_depth_image_normalizes_gazebo_and_realsense_encodings(self):
        real_sense = depth_image_metres(
            np.array([[1000, 0]], dtype=np.uint16), "16UC1", 0.001
        )
        gazebo = depth_image_metres(
            np.array([[1.25, np.nan]], dtype=np.float32), "32FC1"
        )
        np.testing.assert_allclose(real_sense, [[1.0, 0.0]])
        self.assertAlmostEqual(float(gazebo[0, 0]), 1.25)
        self.assertTrue(np.isnan(gazebo[0, 1]))
        with self.assertRaisesRegex(ValueError, "unsupported depth encoding"):
            depth_image_metres(np.zeros((1, 1)), "8UC1")


class TrackerTests(unittest.TestCase):
    @staticmethod
    def detection(index, x_value):
        return TrackDetection(
            index, 0, np.array([x_value * 10, 0, x_value * 10 + 10, 10.0]),
            np.array([x_value, 0.0, 0.2]), 0.9
        )

    def test_kalman_keeps_id_after_short_loss(self):
        tracker = MultiObjectTracker("kalman", maximum_misses=3)
        first = tracker.update([self.detection(0, 0.0)])[0]
        tracker.update([])
        tracker.update([])
        reacquired = tracker.update([self.detection(0, 0.03)])[0]
        self.assertEqual(first, reacquired)

    def test_stone_frame_hungarian_survives_large_image_motion(self):
        tracker = MultiObjectTracker("hungarian", maximum_misses=3)
        first = tracker.update([self.detection(0, 0.0)])[0]
        moved_bbox = self.detection(0, 0.01)
        moved_bbox.bbox += np.array([200.0, 0.0, 200.0, 0.0])
        reacquired = tracker.update([moved_bbox])[0]
        self.assertEqual(first, reacquired)

    def test_default_distance_gate_remains_strict(self):
        tracker = MultiObjectTracker("hungarian", gate_m=0.30)
        initial = self.detection(0, 0.0)
        first = tracker.update([initial])[0]
        biased = self.detection(1, 0.31)
        biased.bbox = initial.bbox.copy()
        second = tracker.update([biased])[1]
        self.assertNotEqual(first, second)

    def test_bbox_override_keeps_stacked_ids_when_depth_moves_to_neighbour(self):
        tracker = MultiObjectTracker(
            "hungarian",
            gate_m=0.30,
            iou_weight=1.0,
            distance_gate_iou_override=0.15,
        )
        lower_bbox = np.array([10.0, 100.0, 40.0, 140.0])
        upper_bbox = np.array([10.0, 50.0, 40.0, 90.0])
        initial = [
            TrackDetection(
                0, 0, lower_bbox, np.array([0.0, 0.0, 0.200]), 0.9
            ),
            TrackDetection(
                1, 0, upper_bbox, np.array([0.0, 0.0, 0.492]), 0.9
            ),
        ]
        initial_ids = tracker.update(initial)

        # Each raw 3D centre is biased more than the 0.30 m gate towards the
        # neighbouring layer. The two image boxes still identify their layers.
        biased = [
            TrackDetection(
                10, 0, lower_bbox, np.array([0.0, 0.0, 0.540]), 0.9
            ),
            TrackDetection(
                11, 0, upper_bbox, np.array([0.0, 0.0, 0.152]), 0.9
            ),
        ]
        biased_ids = tracker.update(biased)

        self.assertEqual(initial_ids[0], biased_ids[10])
        self.assertEqual(initial_ids[1], biased_ids[11])

    def test_bbox_override_cannot_associate_an_arbitrarily_distant_pose(self):
        tracker = MultiObjectTracker(
            "hungarian",
            gate_m=0.30,
            iou_weight=1.0,
            distance_gate_iou_override=0.15,
            distance_gate_iou_override_max_m=0.45,
        )
        initial = self.detection(0, 0.0)
        first = tracker.update([initial])[0]
        impossible = self.detection(1, 2.0)
        impossible.bbox = initial.bbox.copy()
        second = tracker.update([impossible])[1]
        self.assertNotEqual(first, second)

    def test_removed_duplicate_track_cannot_steal_the_next_detection(self):
        tracker = MultiObjectTracker("hungarian", gate_m=0.30)
        first = tracker.update([self.detection(0, 0.00)])[0]
        second = tracker.update([self.detection(1, 0.31)])[1]
        self.assertNotEqual(first, second)
        tracker.remove_track_ids([first])
        reacquired = tracker.update([self.detection(2, 0.30)])[2]
        self.assertEqual(second, reacquired)


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        self.camera_matrix = np.array([
            [100.0, 0.0, 50.0],
            [0.0, 100.0, 50.0],
            [0.0, 0.0, 1.0],
        ])
        self.transform = np.eye(4)
        self.transform[:3, 3] = [0.0, 0.0, 2.0]

    def test_nearer_depth_marks_known_cuboid_as_occluded(self):
        depth = np.full((100, 100), 1.0, dtype=np.float32)
        result = classify_projected_visibility(
            self.transform, self.camera_matrix, depth
        )
        self.assertEqual(result.visibility, "OCCLUDED_PREDICTED")
        self.assertGreater(result.occluder_ratio, 0.9)

    def test_expected_depth_is_detector_miss_not_occlusion(self):
        depth = np.full((100, 100), 2.0, dtype=np.float32)
        result = classify_projected_visibility(
            self.transform, self.camera_matrix, depth
        )
        self.assertEqual(result.visibility, "DETECTOR_MISSED_PREDICTED")

    def test_projection_outside_image_is_reported(self):
        transform = self.transform.copy()
        transform[0, 3] = 5.0
        depth = np.full((100, 100), 2.0, dtype=np.float32)
        result = classify_projected_visibility(
            transform, self.camera_matrix, depth
        )
        self.assertEqual(result.visibility, "OUT_OF_VIEW_PREDICTED")


class PreprocessTests(unittest.TestCase):
    def test_letterbox_shape_and_mapping(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        tensor, scale, left, top, width, height = letterbox(image, 416)
        self.assertEqual(tuple(tensor.shape), (1, 3, 416, 416))
        self.assertAlmostEqual(scale, 0.65)
        self.assertEqual((left, top, width, height), (0, 52, 416, 312))


class StoneExclusionTests(unittest.TestCase):
    @staticmethod
    def detection(mask):
        return SimpleNamespace(
            mask=mask,
            bbox=np.array([4.0, 4.0, 8.0, 8.0]),
        )

    def test_dilation_sizes_are_monotonic_and_raw_depth_is_unchanged(self):
        depth = np.full((15, 15), 2.0, dtype=np.float32)
        original = depth.copy()
        mask = np.zeros(depth.shape, dtype=bool)
        mask[6:9, 6:9] = True
        counts = []
        for size in (3, 5, 7, 9, 11):
            result = build_block_exclusion_mask(
                [self.detection(mask)], depth, size, "dilate"
            )
            counts.append(result.excluded_pixels)
        self.assertEqual(counts, sorted(counts))
        self.assertEqual(len(set(counts)), len(counts))
        np.testing.assert_array_equal(depth, original)

    def test_same_depth_cluster_expands_only_near_the_instance(self):
        depth = np.full((21, 21), 3.0, dtype=np.float32)
        mask = np.zeros(depth.shape, dtype=bool)
        mask[9:12, 9:12] = True
        depth[7:14, 7:14] = 1.8
        result = build_block_exclusion_mask(
            [self.detection(mask)], depth, 3, "depth_cluster"
        )
        self.assertTrue(result.exclusion_mask[7:14, 7:14].all())
        self.assertFalse(result.exclusion_mask[0, 0])
        self.assertGreater(result.depth_cluster_pixels, 0)

    def test_partial_known_wall_survives_central_block_hole(self):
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
        block_mask = np.zeros(depth.shape, dtype=bool)
        block_mask[113:167, 145:176] = True
        image[block_mask] = (45, 45, 45)
        depth[block_mask] = 1.75
        detection = SimpleNamespace(
            mask=block_mask,
            bbox=np.array([145.0, 113.0, 176.0, 167.0]),
        )
        exclusion = build_block_exclusion_mask(
            [detection], depth, 7, "depth_cluster"
        )
        legacy = localize_stone(
            image, depth, camera_matrix, 7,
            exclusion.valid_stone_mask, None, "legacy"
        )
        partial = localize_stone(
            image, depth, camera_matrix, 7,
            exclusion.valid_stone_mask, None, "known_fit"
        )
        self.assertIsNone(legacy)
        self.assertIsNotNone(partial)
        np.testing.assert_allclose(
            partial.transform[:3, 3], [0.0, 0.101, 2.3], atol=0.02
        )


class StoneFrameTrackerTests(unittest.TestCase):
    @staticmethod
    def observation():
        return SimpleNamespace(
            transform=np.eye(4),
            confidence=0.9,
            residual=0.004,
            shape_support=0.7,
            point_count=300,
            source="TEST",
        )

    def test_observed_predicted_and_lost_are_distinct(self):
        tracker = StoneFrameTracker(hold_seconds=1.0, lost_uncertainty_m=0.2)
        camera = np.eye(4)
        observed = tracker.update(self.observation(), 0.0, camera)
        self.assertEqual(observed.state, STONE_OBSERVED)
        moved = np.eye(4)
        moved[0, 3] = 0.10
        predicted = tracker.update(None, 0.4, moved)
        self.assertEqual(predicted.state, STONE_PREDICTED)
        self.assertAlmostEqual(predicted.transform[0, 3], -0.10)
        self.assertGreater(predicted.uncertainty_m, observed.uncertainty_m)
        lost = tracker.update(None, 1.2, moved)
        self.assertEqual(lost.state, STONE_LOST)

    def test_stationary_hold_does_not_require_absolute_odom(self):
        tracker = StoneFrameTracker(hold_seconds=0.5, lost_uncertainty_m=0.2)
        tracker.update(self.observation(), 5.0, None)
        predicted = tracker.update(None, 5.2, None)
        self.assertEqual(predicted.state, STONE_PREDICTED)
        self.assertFalse(predicted.relative_motion_available)


class TemporalStoneEstimatorTests(unittest.TestCase):
    """Regression coverage for fixed-frame temporal stone convergence."""

    @staticmethod
    def transform(position, yaw=0.0):
        cosine, sine = math.cos(yaw), math.sin(yaw)
        transform = np.eye(4)
        transform[:3, :3] = np.array([
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ])
        transform[:3, 3] = position
        return transform

    @staticmethod
    def observation(transform, source="TEST_FULL", absolute_anchor=True):
        return SimpleNamespace(
            transform=np.asarray(transform, dtype=np.float64).copy(),
            confidence=0.95,
            residual=0.003,
            shape_support=0.90,
            point_count=1200,
            source=source,
            absolute_anchor=bool(absolute_anchor),
        )

    def locked_estimator(self, hold_seconds=2.0):
        estimator = TemporalStoneEstimator(
            hold_seconds=hold_seconds,
            minimum_lock_observations=4,
            minimum_effective_observations=0.5,
            lock_uncertainty_m=0.10,
            lock_yaw_uncertainty_deg=10.0,
        )
        truth = self.transform([0.10, -0.05, 2.0], yaw=0.10)
        result = None
        for index in range(4):
            result = estimator.update(
                self.observation(truth),
                index * 0.25,
                np.eye(4),
            )
        self.assertEqual(result.state, STONE_LOCKED)
        return estimator, truth, 0.75

    def test_fixed_world_noise_converges_and_reduces_uncertainty(self):
        truth = self.transform([0.10, -0.05, 2.0])
        rng = np.random.default_rng(11)
        errors = [np.array([0.060, -0.040, 0.030])]
        errors.extend(rng.normal(0.0, 0.012, size=(15, 3)))
        estimator = TemporalStoneEstimator()

        first = None
        final = None
        for index, error in enumerate(errors):
            measurement = truth.copy()
            measurement[:3, 3] += error
            final = estimator.update(
                self.observation(measurement),
                index * 0.25,
                np.eye(4),
            )
            if first is None:
                first = final

        first_error = np.linalg.norm(
            first.fixed_transform[:3, 3] - truth[:3, 3]
        )
        final_error = np.linalg.norm(
            final.fixed_transform[:3, 3] - truth[:3, 3]
        )
        self.assertEqual(first.state, STONE_ACQUIRING)
        self.assertEqual(final.state, STONE_LOCKED)
        self.assertTrue(final.locked)
        self.assertLess(final_error, first_error)
        self.assertLess(final.uncertainty_m, first.uncertainty_m)
        self.assertGreater(final.effective_observations, 2.2)

    def test_moving_camera_prediction_preserves_fixed_stone(self):
        truth_fixed_stone = self.transform(
            [0.10, -0.05, 2.0], yaw=0.10
        )
        estimator = TemporalStoneEstimator(
            minimum_lock_observations=1,
            minimum_effective_observations=0.01,
            minimum_stable_observations=1,
            lock_uncertainty_m=0.20,
            lock_yaw_uncertainty_deg=10.0,
        )
        estimator.update(
            self.observation(truth_fixed_stone), 0.0, np.eye(4)
        )
        fixed_from_current_camera = self.transform(
            [0.40, -0.10, 0.0], yaw=0.20
        )

        predicted = estimator.update(
            None, 0.20, fixed_from_current_camera
        )
        expected = np.linalg.inv(fixed_from_current_camera) @ truth_fixed_stone
        self.assertEqual(predicted.state, STONE_PREDICTED)
        self.assertTrue(predicted.relative_motion_available)
        np.testing.assert_allclose(predicted.transform, expected, atol=1e-10)
        np.testing.assert_allclose(
            predicted.fixed_transform, truth_fixed_stone, atol=1e-10
        )

    def test_square_quarter_turn_is_the_same_rotation(self):
        estimator = TemporalStoneEstimator(
            minimum_lock_observations=2,
            minimum_effective_observations=0.01,
            minimum_stable_observations=2,
            lock_uncertainty_m=0.20,
            lock_yaw_uncertainty_deg=10.0,
        )
        first = self.transform([0.0, 0.0, 2.0], yaw=0.0)
        equivalent = self.transform([0.0, 0.0, 2.0], yaw=math.pi / 2)
        estimator.update(self.observation(first), 0.0, np.eye(4))
        result = estimator.update(
            self.observation(equivalent), 1.0, np.eye(4)
        )

        self.assertEqual(result.state, STONE_LOCKED)
        self.assertTrue(result.observation_accepted)
        self.assertEqual(result.rejected_observations, 0)
        np.testing.assert_allclose(
            result.fixed_transform[:3, :3], np.eye(3), atol=1e-10
        )

    def test_lock_waits_until_biased_initial_pose_has_converged(self):
        estimator = TemporalStoneEstimator(
            window_seconds=2.5,
            minimum_lock_observations=4,
            minimum_effective_observations=0.1,
            minimum_stable_observations=2,
            lock_uncertainty_m=0.20,
            lock_innovation_m=0.003,
            lock_yaw_uncertainty_deg=10.0,
            translation_gate_m=0.30,
        )
        truth = self.transform([0.10, -0.05, 2.0])
        biased = truth.copy()
        biased[2, 3] -= 0.10
        estimator.update(self.observation(biased), 0.0, np.eye(4))
        estimator.update(self.observation(truth), 1.0, np.eye(4))
        converging = estimator.update(
            self.observation(truth), 2.0, np.eye(4)
        )
        self.assertEqual(converging.state, STONE_ACQUIRING)
        self.assertGreater(converging.innovation_m, 0.003)

        estimator.update(self.observation(truth), 3.0, np.eye(4))
        locked = estimator.update(
            self.observation(truth), 4.0, np.eye(4)
        )
        self.assertEqual(locked.state, STONE_LOCKED)
        self.assertGreaterEqual(locked.stable_observations, 2)
        np.testing.assert_allclose(
            locked.fixed_transform[:3, 3], truth[:3, 3], atol=1e-12
        )

    def test_large_translation_outlier_is_rejected(self):
        estimator, truth, last_stamp = self.locked_estimator()
        before = estimator.fixed_transform.copy()
        outlier = truth.copy()
        outlier[0, 3] += 0.35

        result = estimator.update(
            self.observation(outlier), last_stamp + 0.25, np.eye(4)
        )
        self.assertEqual(result.state, STONE_PREDICTED)
        self.assertFalse(result.observation_accepted)
        self.assertEqual(result.source, "OUTLIER_REJECTED")
        self.assertEqual(result.rejected_observations, 1)
        np.testing.assert_allclose(result.fixed_transform, before, atol=1e-12)

    def test_accepted_high_innovation_anchor_temporarily_removes_lock(self):
        estimator, truth, last_stamp = self.locked_estimator()
        shifted = truth.copy()
        shifted[0, 3] += 0.10

        acquiring = estimator.update(
            self.observation(shifted), last_stamp + 0.25, np.eye(4)
        )
        self.assertTrue(acquiring.observation_accepted)
        self.assertEqual(acquiring.stable_observations, 0)
        self.assertGreater(acquiring.innovation_m, 0.035)
        self.assertEqual(acquiring.state, STONE_ACQUIRING)
        self.assertFalse(acquiring.locked)

        result = None
        for index in range(4):
            result = estimator.update(
                self.observation(truth),
                last_stamp + 0.50 + 0.25 * index,
                np.eye(4),
            )
        self.assertEqual(result.state, STONE_LOCKED)
        self.assertTrue(result.locked)

    def test_short_dropout_is_predicted_then_long_dropout_is_lost(self):
        estimator, _, last_stamp = self.locked_estimator(
            hold_seconds=0.5
        )

        predicted = estimator.update(
            None, last_stamp + 0.25, np.eye(4)
        )
        lost = estimator.update(None, last_stamp + 0.65, np.eye(4))
        self.assertEqual(predicted.state, STONE_PREDICTED)
        self.assertIsNotNone(predicted.transform)
        self.assertEqual(lost.state, STONE_LOST)
        self.assertIsNone(lost.transform)
        self.assertGreater(lost.uncertainty_m, predicted.uncertainty_m)

    def test_backward_timestamp_resets_convergence_history(self):
        estimator, truth, _ = self.locked_estimator()
        self.assertGreater(estimator.accepted_observations, 1)

        restarted = estimator.update(
            self.observation(truth), 0.20, np.eye(4)
        )
        self.assertEqual(restarted.state, STONE_ACQUIRING)
        self.assertFalse(restarted.locked)
        self.assertEqual(restarted.accepted_observations, 1)
        self.assertEqual(restarted.rejected_observations, 0)
        self.assertEqual(len(estimator.observations), 1)

    def test_prior_feedback_never_counts_as_independent_frames(self):
        estimator = TemporalStoneEstimator(window_seconds=30.0)
        truth = self.transform([0.0, 0.0, 2.0])
        estimator.update(
            self.observation(truth, source="TEST_FULL"),
            0.0,
            np.eye(4),
        )
        result = None
        for index in range(1, 31):
            result = estimator.update(
                self.observation(
                    truth,
                    source="PARTIAL_KNOWN_BOX_PRIOR_ICP",
                    absolute_anchor=False,
                ),
                index * 0.25,
                np.eye(4),
            )

        self.assertEqual(result.accepted_observations, 1)
        self.assertAlmostEqual(result.effective_observations, 1.0)
        self.assertEqual(len(estimator.observations), 1)
        np.testing.assert_allclose(
            result.fixed_transform, truth, atol=1e-12
        )

    def test_partial_observation_cannot_bootstrap_absolute_stone_pose(self):
        estimator = TemporalStoneEstimator()
        partial = self.observation(
            self.transform([0.0, 0.17, 2.0]),
            source="RGB_DEPTH_RANSAC_PARTIAL",
            absolute_anchor=False,
        )

        result = estimator.update(partial, 0.0, np.eye(4))

        self.assertEqual(result.state, STONE_LOST)
        self.assertFalse(result.observation_accepted)
        self.assertEqual(result.source, "NON_ANCHOR_BOOTSTRAP_REJECTED")
        self.assertIsNone(result.fixed_transform)
        self.assertEqual(result.accepted_observations, 0)

    def test_prolonged_lost_retains_anchor_and_guards_relocalization(self):
        estimator = TemporalStoneEstimator(
            hold_seconds=0.5,
            reinitialize_seconds=1.0,
            relocalization_translation_gate_m=0.075,
            minimum_relocalization_anchor_observations=2,
            minimum_lock_observations=4,
            minimum_effective_observations=0.5,
            minimum_stable_observations=2,
            lock_uncertainty_m=0.10,
            lock_yaw_uncertainty_deg=10.0,
        )
        truth = self.transform([10.6998, 2.5019, 0.199], yaw=0.0)
        locked = None
        for index in range(4):
            locked = estimator.update(
                self.observation(truth), index * 0.25, np.eye(4)
            )
        self.assertEqual(locked.state, STONE_LOCKED)
        retained = estimator.fixed_transform.copy()
        retained_count = estimator.accepted_observations

        look_away_camera = self.transform(
            [0.0, 0.0, 0.0], yaw=math.radians(80.0)
        )
        lost = estimator.update(None, 10.0, look_away_camera)
        self.assertEqual(lost.state, STONE_LOST)
        self.assertIsNone(lost.transform)
        np.testing.assert_allclose(lost.fixed_transform, retained, atol=1e-12)

        oblique_camera = self.transform(
            [0.0, 0.0, 0.0], yaw=math.radians(25.0)
        )
        expected_prior = np.linalg.inv(oblique_camera) @ retained
        np.testing.assert_allclose(
            estimator.preview(oblique_camera, 10.0),
            expected_prior,
            atol=1e-12,
        )

        # This reproduces the observed cold-start failure: the oblique fit is
        # plausible but its visible-fragment midpoint biases fixed Y by 169 mm.
        biased = truth.copy()
        biased[:3, 3] = [10.6986, 2.6712, 0.199]
        biased_camera = np.linalg.inv(oblique_camera) @ biased
        rejected = estimator.update(
            self.observation(biased_camera), 10.25, oblique_camera
        )
        self.assertEqual(rejected.state, STONE_LOST)
        self.assertFalse(rejected.observation_accepted)
        self.assertEqual(
            rejected.source, "RELOCALIZATION_OUTLIER_REJECTED"
        )
        self.assertTrue(rejected.relocalization_pending)
        self.assertEqual(
            rejected.accepted_observations, retained_count
        )
        np.testing.assert_allclose(
            rejected.fixed_transform, retained, atol=1e-12
        )

        # A prior-derived partial observation may validate current Depth, but it
        # is not independent evidence and cannot replace/unlock the anchor.
        truth_camera = np.linalg.inv(oblique_camera) @ truth
        validation = estimator.update(
            self.observation(
                truth_camera,
                source="PARTIAL_KNOWN_BOX_PRIOR_ICP",
                absolute_anchor=False,
            ),
            10.50,
            oblique_camera,
        )
        self.assertEqual(validation.state, STONE_ACQUIRING)
        self.assertTrue(validation.observation_accepted)
        self.assertTrue(validation.relocalization_pending)
        self.assertEqual(validation.relocalization_anchor_observations, 0)
        self.assertEqual(validation.accepted_observations, retained_count)
        np.testing.assert_allclose(
            validation.fixed_transform, retained, atol=1e-12
        )

        first_anchor = estimator.update(
            self.observation(truth_camera), 10.75, oblique_camera
        )
        relocked = estimator.update(
            self.observation(truth_camera), 11.00, oblique_camera
        )
        self.assertEqual(first_anchor.state, STONE_ACQUIRING)
        self.assertEqual(first_anchor.relocalization_anchor_observations, 1)
        self.assertEqual(relocked.state, STONE_LOCKED)
        self.assertFalse(relocked.relocalization_pending)
        self.assertEqual(relocked.relocalization_anchor_observations, 2)
        np.testing.assert_allclose(
            relocked.fixed_transform, truth, atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
