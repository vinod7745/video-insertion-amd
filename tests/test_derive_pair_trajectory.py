from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from derive_pair_trajectory import derive_trajectory


class DerivePairTrajectoryTests(unittest.TestCase):
    def test_derives_moving_inserted_region(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / "source.mp4"
            result_path = root / "result.mp4"
            size = (240, 140)
            source_writer = cv2.VideoWriter(
                str(source_path), cv2.VideoWriter_fourcc(*"mp4v"), 12, size
            )
            result_writer = cv2.VideoWriter(
                str(result_path), cv2.VideoWriter_fourcc(*"mp4v"), 12, size
            )
            for index in range(12):
                source = np.full((size[1], size[0], 3), 120, np.uint8)
                result = source.copy()
                cv2.rectangle(result, (30 + 4 * index, 70), (90 + 4 * index, 120), (0, 0, 230), -1)
                source_writer.write(source)
                result_writer.write(result)
            source_writer.release()
            result_writer.release()

            output = root / "trajectory.json"
            preview = root / "preview.png"
            derived = derive_trajectory(
                source_path,
                result_path,
                output,
                preview,
                threshold=20,
                min_y_ratio=0.2,
                min_area_ratio=0.002,
            )
            payload = json.loads(output.read_text())
            self.assertEqual(derived.frames, 12)
            self.assertEqual(len(payload["frames"]), 12)
            self.assertGreater(
                payload["frames"][-1]["center_x"],
                payload["frames"][0]["center_x"] + 30,
            )
            self.assertTrue(preview.is_file())


if __name__ == "__main__":
    unittest.main()
