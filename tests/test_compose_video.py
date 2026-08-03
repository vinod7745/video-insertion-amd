from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from compose_video import (
    Config,
    MediaInfo,
    Placement,
    build_host_relative_trajectory,
    build_keyframe_trajectory,
    build_tracked_trajectory,
    composite_frame,
    load_asset,
)


class ComposeVideoTests(unittest.TestCase):
    def test_asset_loader_crops_transparent_margin(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "asset.png"
            asset = np.zeros((80, 120, 4), dtype=np.uint8)
            asset[20:60, 30:90] = (20, 40, 220, 255)
            self.assertTrue(cv2.imwrite(str(path), asset))
            cropped = load_asset(path)
            self.assertEqual(cropped.shape, (40, 60, 4))

    def test_composite_preserves_pixels_outside_edit_mask(self) -> None:
        yy, xx = np.mgrid[:90, :140]
        frame = np.dstack((xx % 255, yy % 255, (xx + yy) % 255)).astype(np.uint8)
        asset = np.zeros((30, 60, 4), dtype=np.uint8)
        asset[3:27, 4:56, :3] = (30, 30, 230)
        asset[3:27, 4:56, 3] = 255
        placement = Placement(0, 70, 45, 60, 30)
        output, masks, metrics = composite_frame(frame, asset, placement, Config(preserve_audio=False))

        background = masks["evaluation_background"] > 0
        self.assertTrue(np.array_equal(output[background], frame[background]))
        self.assertEqual(metrics["back_l1"], 0.0)
        self.assertGreater(np.count_nonzero(masks["object"]), 0)
        self.assertGreater(np.count_nonzero(masks["boundary_ring"]), 0)
        expected_boundary = cv2.subtract(
            cv2.dilate(masks["object"], np.ones((5, 5), np.uint8)),
            masks["object"],
        )
        expected_boundary = cv2.bitwise_and(expected_boundary, masks["placement"])
        self.assertTrue(np.array_equal(masks["boundary_ring"], expected_boundary))
        self.assertTrue(
            np.array_equal(masks["evaluation_background"], cv2.bitwise_not(masks["placement"]))
        )
        for mask in masks.values():
            self.assertEqual(mask.dtype, np.uint8)
            self.assertTrue(set(np.unique(mask)).issubset({0, 255}))

    def test_occluder_mask_keeps_original_foreground(self) -> None:
        frame = np.full((80, 120, 3), (80, 120, 160), dtype=np.uint8)
        asset = np.zeros((30, 60, 4), dtype=np.uint8)
        asset[:, :, :3] = (20, 20, 230)
        asset[:, :, 3] = 255
        occluder = np.zeros((80, 120), dtype=np.uint8)
        occluder[:, 60:] = 255
        placement = Placement(0, 60, 40, 60, 30)
        output, masks, _ = composite_frame(
            frame,
            asset,
            placement,
            Config(preserve_audio=False),
            occluder,
        )
        self.assertTrue(np.array_equal(output[:, 60:], frame[:, 60:]))
        self.assertGreater(np.count_nonzero(output[:, :60] != frame[:, :60]), 0)
        self.assertEqual(np.count_nonzero(masks["object"][:, 60:]), 0)

    def test_object_mask_override_can_trim_the_visible_object(self) -> None:
        frame = np.full((80, 120, 3), (80, 120, 160), dtype=np.uint8)
        asset = np.zeros((30, 60, 4), dtype=np.uint8)
        asset[:, :, :3] = (20, 20, 230)
        asset[:, :, 3] = 255
        override = np.zeros((80, 120), dtype=np.uint8)
        override[:, :60] = 255
        placement = Placement(0, 60, 40, 60, 30)
        output, masks, _ = composite_frame(
            frame,
            asset,
            placement,
            Config(preserve_audio=False, shadow_strength=0.0),
            object_mask_override=override,
        )
        self.assertEqual(np.count_nonzero(masks["object"][:, 60:]), 0)
        self.assertTrue(np.array_equal(output[:, 60:], frame[:, 60:]))

    def test_bottom_anchor_preserves_ground_contact_for_wide_asset(self) -> None:
        frame = np.full((100, 140, 3), 150, dtype=np.uint8)
        asset = np.zeros((20, 60, 4), dtype=np.uint8)
        asset[:, :, :3] = (30, 80, 210)
        asset[:, :, 3] = 255
        placement = Placement(0, 70, 50, 60, 60)
        _, masks, _ = composite_frame(
            frame,
            asset,
            placement,
            Config(
                preserve_audio=False,
                shadow_strength=0.0,
                asset_anchor="bottom_center",
            ),
        )
        points = cv2.findNonZero(masks["object"])
        self.assertIsNotNone(points)
        _, y, _, height = cv2.boundingRect(points)
        self.assertEqual(y + height, 80)

    def test_write_budget_is_independent_from_render_pose(self) -> None:
        frame = np.full((100, 140, 3), 150, dtype=np.uint8)
        asset = np.zeros((20, 40, 4), dtype=np.uint8)
        asset[:, :, :3] = (30, 80, 210)
        asset[:, :, 3] = 255
        render_pose = Placement(0, 70, 50, 40, 20)
        write_budget = Placement(0, 70, 50, 80, 60)
        _, masks, _ = composite_frame(
            frame,
            asset,
            render_pose,
            Config(preserve_audio=False, shadow_strength=0.0),
            write_budget=write_budget,
        )
        self.assertGreater(
            np.count_nonzero(masks["placement"]),
            np.count_nonzero(masks["object"]),
        )

    def test_nearly_full_frame_placement_is_rejected(self) -> None:
        frame = np.full((40, 60, 3), 100, dtype=np.uint8)
        asset = np.zeros((30, 50, 4), dtype=np.uint8)
        asset[:, :, :3] = (20, 20, 230)
        asset[:, :, 3] = 255
        with self.assertRaisesRegex(ValueError, "evaluable background"):
            composite_frame(
                frame,
                asset,
                Placement(0, 30, 20, 60, 40),
                Config(preserve_audio=False),
            )

    def test_keyframes_interpolate_in_source_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.json"
            path.write_text(
                json.dumps(
                    {
                        "coordinate_space": "normalized",
                        "frames": [
                            {"frame_index": 0, "center_x": 0.2, "center_y": 0.3, "width": 0.1, "height": 0.1},
                            {"frame_index": 4, "center_x": 0.6, "center_y": 0.5, "width": 0.2, "height": 0.2},
                        ],
                    }
                )
            )
            media = MediaInfo(200, 100, 24.0, 5, "mp4v")
            config = Config(mode="keyframes", keyframes_path=path, max_frames=5)
            trajectory = build_keyframe_trajectory(config, media)

            self.assertEqual(len(trajectory), 5)
            self.assertAlmostEqual(trajectory[2].center_x, 80.0)
            self.assertAlmostEqual(trajectory[2].center_y, 40.0)
            self.assertAlmostEqual(trajectory[2].width, 30.0)

    def test_host_relative_trajectory_preserves_frame_zero_offset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            masks = Path(directory) / "host"
            masks.mkdir()
            for index in range(5):
                mask = np.zeros((100, 200), np.uint8)
                cv2.rectangle(mask, (30 + index * 4, 20), (90 + index * 4, 60), 255, -1)
                self.assertTrue(cv2.imwrite(str(masks / f"{index:05d}.png"), mask))
            media = MediaInfo(200, 100, 20.0, 5, "mp4v")
            config = Config(
                mode="host_relative",
                host_mask_dir=masks,
                center_norm=(0.65, 0.70),
                size_norm=(0.20, 0.15),
                max_frames=5,
            )
            trajectory, diagnostics = build_host_relative_trajectory(config, media)
            self.assertEqual(len(trajectory), 5)
            self.assertAlmostEqual(trajectory[-1].center_x - trajectory[0].center_x, 16.0)
            self.assertAlmostEqual(trajectory[-1].center_y, trajectory[0].center_y)
            self.assertTrue(all(item["status"] == "ok" for item in diagnostics))

    def test_surface_tracking_recovers_known_camera_translation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.mp4"
            rng = np.random.default_rng(7)
            base = rng.integers(0, 256, (160, 240, 3), dtype=np.uint8)
            base = cv2.GaussianBlur(base, (3, 3), 0)
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (240, 160)
            )
            self.assertTrue(writer.isOpened())
            for index in range(10):
                matrix = np.float32([[1, 0, index * 2], [0, 1, index]])
                frame = cv2.warpAffine(base, matrix, (240, 160), borderMode=cv2.BORDER_REFLECT)
                writer.write(frame)
            writer.release()

            media = MediaInfo(240, 160, 20.0, 10, "mp4v")
            config = Config(
                input_video=path,
                mode="track_surface",
                center_norm=(0.50, 0.60),
                size_norm=(0.16, 0.14),
                track_roi_norm=(0.05, 0.05, 0.90, 0.45),
                max_frames=10,
                preserve_audio=False,
            )
            trajectory, diagnostics = build_tracked_trajectory(config, media)
            for index, placement in enumerate(trajectory):
                self.assertAlmostEqual(placement.center_x, 120 + index * 2, delta=1.5)
                self.assertAlmostEqual(placement.center_y, 96 + index, delta=1.5)
            self.assertTrue(all(item["status"] in {"reference", "ok"} for item in diagnostics))


if __name__ == "__main__":
    unittest.main()
