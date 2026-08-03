from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from segmentation import (
    SegmentationConfig,
    extract_anchor_rgba,
    mean_positive_logit,
    score_mask,
    segment_from_difference,
)


class SegmentationTests(unittest.TestCase):
    def test_difference_segmentation_extracts_anchor_object(self) -> None:
        source = np.full((120, 180, 3), (80, 100, 120), np.uint8)
        edited = source.copy()
        cv2.ellipse(edited, (95, 70), (28, 18), 0, 0, 360, (20, 20, 230), -1)
        placement = np.zeros(source.shape[:2], np.uint8)
        placement[40:100, 55:135] = 255

        mask = segment_from_difference(source, edited, placement)

        self.assertGreater(np.count_nonzero(mask), 1200)
        self.assertEqual(np.count_nonzero(mask[placement == 0]), 0)
        self.assertGreater(mask[70, 95], 0)

    def test_confidence_rejects_area_explosion(self) -> None:
        expected = np.zeros((100, 120), np.uint8)
        expected[35:65, 45:75] = 255
        exploded = np.zeros_like(expected)
        exploded[5:95, 5:115] = 255
        confidence = score_mask(exploded, expected, SegmentationConfig())
        self.assertFalse(confidence.accepted)
        self.assertGreater(confidence.area_ratio, 2.5)

    def test_extract_anchor_rgba_writes_real_alpha(self) -> None:
        frame = np.full((80, 120, 3), (60, 90, 140), np.uint8)
        mask = np.zeros((80, 120), np.uint8)
        cv2.circle(mask, (60, 40), 18, 255, -1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "object.png"
            extract_anchor_rgba(frame, mask, path, feather_px=1.0, padding=0)
            rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            self.assertEqual(rgba.shape[2], 4)
            self.assertTrue(np.any(rgba[:, :, 3] == 0))
            self.assertTrue(np.any(rgba[:, :, 3] == 255))

    def test_sam2_logit_confidence_uses_native_resolution(self) -> None:
        logits = np.array([[-2.0, 1.0], [3.0, -1.0]], dtype=np.float32)
        self.assertEqual(mean_positive_logit(logits), 2.0)
        self.assertEqual(mean_positive_logit(np.full((2, 2), -1.0)), -20.0)


if __name__ == "__main__":
    unittest.main()
