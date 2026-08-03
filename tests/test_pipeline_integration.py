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

from compose_video import Placement
from run_pipeline import PipelineConfig, _rebase_trajectory_to_anchor_mask, run_pipeline


class PipelineIntegrationTests(unittest.TestCase):
    def test_render_trajectory_preserves_anchor_mask_pose(self) -> None:
        placements = [
            Placement(0, 100, 80, 80, 60),
            Placement(1, 120, 90, 120, 90),
        ]
        mask = np.zeros((160, 240), np.uint8)
        mask[70:100, 80:140] = 255

        render = _rebase_trajectory_to_anchor_mask(placements, mask)

        self.assertAlmostEqual(render[0].center_x, 110.0)
        self.assertAlmostEqual(render[0].center_y, 85.0)
        self.assertAlmostEqual(render[0].width, 60.0)
        self.assertAlmostEqual(render[0].height, 30.0)
        self.assertAlmostEqual(render[1].center_x, 135.0)
        self.assertAlmostEqual(render[1].center_y, 97.5)
        self.assertAlmostEqual(render[1].width, 90.0)
        self.assertAlmostEqual(render[1].height, 45.0)

    def _write_video(self, path: Path, count: int = 8) -> None:
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (160, 120)
        )
        self.assertTrue(writer.isOpened())
        for index in range(count):
            yy, xx = np.mgrid[:120, :160]
            frame = np.dstack(
                (
                    (xx + index * 2) % 255,
                    (yy * 2) % 255,
                    (xx + yy) % 255,
                )
            ).astype(np.uint8)
            writer.write(frame)
        writer.release()

    def _write_asset(self, path: Path) -> None:
        asset = np.zeros((50, 80, 4), np.uint8)
        cv2.ellipse(asset, (40, 27), (32, 18), 0, 0, 360, (30, 30, 225, 255), -1)
        cv2.circle(asset, (25, 43), 6, (15, 15, 15, 255), -1)
        cv2.circle(asset, (55, 43), 6, (15, 15, 15, 255), -1)
        self.assertTrue(cv2.imwrite(str(path), asset))

    def test_weight_free_pipeline_writes_complete_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "input.mp4"
            asset = root / "asset.png"
            output = root / "output"
            self._write_video(video)
            self._write_asset(asset)

            result = run_pipeline(
                PipelineConfig(
                    input_video=video,
                    output_dir=output,
                    object_prompt="a small red toy car",
                    reference_asset=asset,
                    placement_mode="static",
                    center_norm=(0.55, 0.58),
                    size_norm=(0.32, 0.28),
                    max_frames=8,
                    anchor_mode="composite",
                    anchor_segmentation="provided",
                    mask_propagation="geometry",
                    preserve_audio=False,
                )
            )

            self.assertTrue(result.final_video.is_file())
            self.assertEqual(result.video_result.frames_written, 8)
            self.assertEqual(result.propagation.backend, "geometry")
            for name in ("placement", "object", "boundary_ring", "evaluation_background"):
                self.assertEqual(len(list((output / "masks" / name).glob("*.png"))), 8)
            composition = json.loads((output / "composition_report.json").read_text())
            evaluation = json.loads((output / "evaluation.json").read_text())
            self.assertEqual(composition["max_back_l1_before_encoding"], 0.0)
            self.assertTrue(evaluation["back_l1"]["passed"])


if __name__ == "__main__":
    unittest.main()
