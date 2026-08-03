import unittest

import numpy as np

from src.pipeline_v2.timeline import (
    interpolate_camera_poses,
    interpolate_intrinsics,
    project_to_rotation_matrix,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
)


class PipelineV2TimelineTests(unittest.TestCase):
    def test_rotation_quaternion_round_trip(self):
        angle = np.radians(37.0)
        rotation = np.array(
            [
                [np.cos(angle), 0.0, np.sin(angle)],
                [0.0, 1.0, 0.0],
                [-np.sin(angle), 0.0, np.cos(angle)],
            ]
        )
        recovered = quaternion_to_rotation_matrix(
            rotation_matrix_to_quaternion(rotation)
        )
        np.testing.assert_allclose(recovered, rotation, atol=1e-7)

    def test_pose_interpolation_uses_slerp_and_linear_translation(self):
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        angle = np.radians(90.0)
        poses[1, :3, :3] = np.array(
            [
                [np.cos(angle), 0.0, np.sin(angle)],
                [0.0, 1.0, 0.0],
                [-np.sin(angle), 0.0, np.cos(angle)],
            ]
        )
        poses[1, :3, 3] = [2.0, 4.0, 6.0]
        result = interpolate_camera_poses(
            poses, np.array([0, 2]), 3, mode="linear"
        )
        np.testing.assert_allclose(result[1, :3, 3], [1.0, 2.0, 3.0])
        expected_angle = np.radians(45.0)
        expected_rotation = np.array(
            [
                [np.cos(expected_angle), 0.0, np.sin(expected_angle)],
                [0.0, 1.0, 0.0],
                [-np.sin(expected_angle), 0.0, np.cos(expected_angle)],
            ]
        )
        np.testing.assert_allclose(result[1, :3, :3], expected_rotation, atol=1e-7)

    def test_smooth_pose_interpolation_reduces_keyframe_velocity_jump(self):
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, 0, 3] = [0.0, 1.0, 4.0]
        keys = np.array([0, 10, 20])
        linear = interpolate_camera_poses(poses, keys, 21, mode="linear")
        smooth = interpolate_camera_poses(poses, keys, 21, mode="smooth")

        linear_jump = abs(
            (linear[10, 0, 3] - linear[9, 0, 3])
            - (linear[11, 0, 3] - linear[10, 0, 3])
        )
        smooth_jump = abs(
            (smooth[10, 0, 3] - smooth[9, 0, 3])
            - (smooth[11, 0, 3] - smooth[10, 0, 3])
        )
        self.assertLess(smooth_jump, linear_jump * 0.25)
        np.testing.assert_allclose(smooth[keys], poses, atol=1e-8)

    def test_squad_reduces_angular_speed_jump(self):
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        for index, degrees in enumerate((0.0, 10.0, 60.0)):
            angle = np.radians(degrees)
            poses[index, :3, :3] = np.array(
                [
                    [np.cos(angle), 0.0, np.sin(angle)],
                    [0.0, 1.0, 0.0],
                    [-np.sin(angle), 0.0, np.cos(angle)],
                ]
            )
        keys = np.array([0, 10, 20])
        linear = interpolate_camera_poses(poses, keys, 21, mode="linear")
        smooth = interpolate_camera_poses(poses, keys, 21, mode="smooth")

        def angular_step(first, second):
            relative = first.T @ second
            return np.arccos(
                np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
            )

        linear_jump = abs(
            angular_step(linear[9, :3, :3], linear[10, :3, :3])
            - angular_step(linear[10, :3, :3], linear[11, :3, :3])
        )
        smooth_jump = abs(
            angular_step(smooth[9, :3, :3], smooth[10, :3, :3])
            - angular_step(smooth[10, :3, :3], smooth[11, :3, :3])
        )
        self.assertLess(smooth_jump, linear_jump * 0.25)

    def test_intrinsics_are_scaled_before_interpolation(self):
        keys = np.array(
            [
                [[100.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]],
                [[120.0, 0.0, 52.0], [0.0, 140.0, 42.0], [0.0, 0.0, 1.0]],
            ]
        )
        result = interpolate_intrinsics(
            keys,
            np.array([0, 2]),
            3,
            source_size=(100, 80),
            target_size=(200, 160),
            mode="interpolate",
        )
        self.assertAlmostEqual(result[1, 0, 0], 220.0)
        self.assertAlmostEqual(result[1, 1, 1], 260.0)
        self.assertAlmostEqual(result[1, 0, 2], 102.0)
        self.assertAlmostEqual(result[1, 1, 2], 82.0)

    def test_median_intrinsics_remove_keyframe_focal_breathing(self):
        keys = np.array(
            [
                [[100.0, 0.0, 50.0], [0.0, 102.0, 40.0], [0.0, 0.0, 1.0]],
                [[130.0, 0.0, 52.0], [0.0, 132.0, 42.0], [0.0, 0.0, 1.0]],
                [[110.0, 0.0, 51.0], [0.0, 112.0, 41.0], [0.0, 0.0, 1.0]],
            ]
        )
        result = interpolate_intrinsics(
            keys,
            np.array([0, 2, 4]),
            5,
            source_size=(100, 80),
            target_size=(100, 80),
            mode="median",
        )
        np.testing.assert_allclose(result[:, 0, 0], 110.0)
        np.testing.assert_allclose(result[:, 1, 1], 112.0)

    def test_near_rotation_is_projected_and_reflection_is_rejected(self):
        noisy = np.eye(3)
        noisy[0, 1] = 1e-4
        projected = project_to_rotation_matrix(noisy)
        np.testing.assert_allclose(projected.T @ projected, np.eye(3), atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(projected), 1.0)
        reflected = np.diag([-1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            project_to_rotation_matrix(reflected)


if __name__ == "__main__":
    unittest.main()
