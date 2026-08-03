from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from object_masking import (
    MaskingConfig,
    create_chroma_alpha,
    prepare_object_asset,
)


class ObjectMaskingTests(unittest.TestCase):
    def test_chroma_mask_removes_border_and_enclosed_green(self) -> None:
        image = np.full((120, 160, 3), (0, 255, 0), dtype=np.uint8)
        cv2.rectangle(image, (35, 30), (125, 95), (20, 20, 225), -1)
        cv2.circle(image, (80, 60), 12, (0, 150, 0), -1)
        rgba, metadata = create_chroma_alpha(image, MaskingConfig(edge_blur_sigma=0.0))

        self.assertEqual(int(rgba[0, 0, 3]), 0)
        self.assertGreater(int(rgba[40, 45, 3]), 240)
        self.assertEqual(int(rgba[60, 80, 3]), 0)
        self.assertGreater(metadata["foreground_coverage"], 0.20)

    def test_prepare_asset_writes_cropped_rgba_and_alpha(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            destination = root / "asset.png"
            image = np.full((100, 140, 3), (0, 255, 0), dtype=np.uint8)
            cv2.ellipse(image, (70, 50), (40, 22), 0, 0, 360, (20, 30, 220), -1)
            self.assertTrue(cv2.imwrite(str(source), image))

            result = prepare_object_asset(source, destination)
            output = cv2.imread(str(destination), cv2.IMREAD_UNCHANGED)
            self.assertTrue(destination.is_file())
            self.assertTrue(result.alpha_mask_path.is_file())
            self.assertEqual(output.shape[2], 4)
            self.assertLess(output.shape[0], image.shape[0])
            self.assertLess(output.shape[1], image.shape[1])

    def test_nearly_empty_rgba_asset_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            destination = root / "asset.png"
            image = np.zeros((100, 140, 4), dtype=np.uint8)
            image[50, 70] = (20, 30, 220, 255)
            self.assertTrue(cv2.imwrite(str(source), image))
            with self.assertRaisesRegex(ValueError, "coverage"):
                prepare_object_asset(source, destination)


if __name__ == "__main__":
    unittest.main()
