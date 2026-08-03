from __future__ import annotations

import unittest

import numpy as np

from anchor_editing import AnchorQualityError, _validate_generated_anchor


class AnchorEditingTests(unittest.TestCase):
    def test_dark_patch_is_rejected(self) -> None:
        source = np.full((40, 60, 3), 120, np.uint8)
        generated = source.copy()
        mask = np.zeros((40, 60), np.uint8)
        mask[10:30, 15:45] = 255
        generated[mask > 0] = 0
        with self.assertRaisesRegex(AnchorQualityError, "dark patch"):
            _validate_generated_anchor(source, generated, mask)

    def test_visible_non_dark_edit_is_accepted(self) -> None:
        source = np.full((40, 60, 3), 120, np.uint8)
        generated = source.copy()
        mask = np.zeros((40, 60), np.uint8)
        mask[10:30, 15:45] = 255
        generated[15:25, 22:38] = (30, 30, 220)
        metrics = _validate_generated_anchor(source, generated, mask)
        self.assertGreater(metrics["changed_fraction_inside_placement"], 0.01)


if __name__ == "__main__":
    unittest.main()
