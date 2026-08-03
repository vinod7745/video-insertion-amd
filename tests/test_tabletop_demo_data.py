from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2

from tabletop_demo_data import create_tabletop_demo


class TabletopDemoDataTests(unittest.TestCase):
    def test_reference_colab_geometry_and_trajectory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = create_tabletop_demo(Path(directory))
            cap = cv2.VideoCapture(str(paths.video))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 24)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 640)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), 384)
            ok, first_frame = cap.read()
            self.assertTrue(ok)
            self.assertGreater(int(first_frame[300, 300, 2]), int(first_frame[300, 300, 0]))
            cap.release()

            payload = json.loads(paths.trajectory.read_text())
            frames = payload["frames"]
            self.assertEqual(payload["coordinate_space"], "source_pixels")
            self.assertEqual(len(frames), 24)
            self.assertEqual(frames[0]["center_x"], 272)
            self.assertEqual(frames[0]["center_y"], 280)
            self.assertEqual(frames[0]["width"], 160)
            self.assertEqual(frames[0]["height"], 146)
            self.assertEqual(frames[-1]["center_x"], 152)
            self.assertTrue(paths.preview.is_file())


if __name__ == "__main__":
    unittest.main()
