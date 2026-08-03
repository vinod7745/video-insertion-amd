import unittest

import numpy as np

from src.pipeline_v2.geometry import (
    blender_camera_parameters,
    depth_visibility_mask,
    intersect_pixel_with_plane,
    opencv_camera_to_blender,
    project_world_point,
    semantic_occlusion_mask,
    z_depth_to_ray_depth,
)


class PipelineV2GeometryTests(unittest.TestCase):
    def setUp(self):
        self.intrinsics = np.array(
            [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]]
        )
        self.camera_to_world = np.eye(4)

    def test_center_pixel_intersects_front_plane(self):
        point, distance = intersect_pixel_with_plane(
            self.intrinsics,
            self.camera_to_world,
            np.array([0.0, 0.0, 1.0]),
            -5.0,
            50.0,
            40.0,
        )
        np.testing.assert_allclose(point, [0.0, 0.0, 5.0])
        self.assertAlmostEqual(distance, 5.0)

    def test_intersection_projects_back_to_original_pixel(self):
        point, _ = intersect_pixel_with_plane(
            self.intrinsics,
            self.camera_to_world,
            np.array([0.0, 0.0, 1.0]),
            -5.0,
            65.0,
            52.0,
        )
        pixel = project_world_point(point, self.intrinsics, self.camera_to_world)
        np.testing.assert_allclose(pixel, [65.0, 52.0])

    def test_blender_camera_looks_along_opencv_forward(self):
        blender_pose = opencv_camera_to_blender(self.camera_to_world)
        blender_forward = blender_pose[:3, :3] @ np.array([0.0, 0.0, -1.0])
        np.testing.assert_allclose(blender_forward, [0.0, 0.0, 1.0])
        self.assertAlmostEqual(np.linalg.det(blender_pose[:3, :3]), 1.0)

    def test_z_depth_is_converted_to_distance_along_pixel_ray(self):
        depth_z = np.full((81, 101), 5.0, dtype=np.float32)
        ray_depth = z_depth_to_ray_depth(depth_z, self.intrinsics)
        self.assertAlmostEqual(float(ray_depth[40, 50]), 5.0)
        expected = 5.0 * np.sqrt(1.0 + 0.5**2 + 0.4**2)
        self.assertAlmostEqual(float(ray_depth[0, 0]), expected, places=5)

    def test_scene_in_front_occludes_rendered_object(self):
        object_depth = np.array([[3.0, 3.0, 3.0]], dtype=np.float32)
        scene_depth = np.array([[2.0, 4.0, np.nan]], dtype=np.float32)
        support = np.ones_like(object_depth, dtype=bool)
        visible, occluder, unknown = depth_visibility_mask(
            object_depth,
            scene_depth,
            support,
        )
        np.testing.assert_array_equal(occluder, [[True, False, False]])
        np.testing.assert_array_equal(unknown, [[False, False, True]])
        np.testing.assert_array_equal(visible, [[False, True, False]])

    def test_unknown_depth_can_explicitly_show_object(self):
        visible, _, unknown = depth_visibility_mask(
            np.array([[2.0]], dtype=np.float32),
            np.array([[np.nan]], dtype=np.float32),
            np.array([[True]]),
            show_object_on_unknown=True,
        )
        self.assertTrue(bool(unknown[0, 0]))
        self.assertTrue(bool(visible[0, 0]))

    def test_semantic_mask_uses_coherent_front_ordering(self):
        object_depth = np.full((8, 8), 3.0, dtype=np.float32)
        scene_depth = np.full((8, 8), 2.0, dtype=np.float32)
        scene_depth[2, 2] = 9.0
        support = np.ones((8, 8), dtype=bool)
        person = np.zeros((8, 8), dtype=bool)
        person[1:7, 1:7] = True

        occluder, diagnostics = semantic_occlusion_mask(
            object_depth,
            scene_depth,
            support,
            person,
            minimum_depth_samples=8,
        )

        np.testing.assert_array_equal(occluder, person)
        self.assertTrue(diagnostics["semantic_foreground"])

    def test_semantic_mask_does_not_cut_render_for_background_subject(self):
        object_depth = np.full((8, 8), 2.0, dtype=np.float32)
        scene_depth = np.full((8, 8), 4.0, dtype=np.float32)
        support = np.ones((8, 8), dtype=bool)
        person = np.ones((8, 8), dtype=bool)

        occluder, diagnostics = semantic_occlusion_mask(
            object_depth,
            scene_depth,
            support,
            person,
            minimum_depth_samples=8,
        )

        self.assertFalse(occluder.any())
        self.assertFalse(diagnostics["semantic_foreground"])

    def test_blender_parameters_preserve_unequal_focal_lengths_and_center(self):
        intrinsics = np.array(
            [[900.0, 0.0, 947.5], [0.0, 960.0, 533.25], [0.0, 0.0, 1.0]]
        )
        width, height = 1920, 1080
        parameters = blender_camera_parameters(intrinsics, width, height)
        recovered_fx = parameters["lens_mm"] / parameters["sensor_width_mm"] * width
        recovered_fy = recovered_fx * parameters["pixel_aspect_y"]
        recovered_cx = (width - 1.0) / 2.0 - parameters["shift_x"] * width
        recovered_cy = (
            (height - 1.0) / 2.0
            + parameters["shift_y"] * width / parameters["pixel_aspect_y"]
        )
        np.testing.assert_allclose(
            [recovered_fx, recovered_fy, recovered_cx, recovered_cy],
            [900.0, 960.0, 947.5, 533.25],
        )


if __name__ == "__main__":
    unittest.main()
