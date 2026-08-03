import unittest

import numpy as np

from src.pipeline_v2.depth_composite import alpha_composite


class PipelineV2DepthCompositeTests(unittest.TestCase):
    def test_background_is_unchanged_outside_visible_alpha(self):
        frame = np.full((3, 4, 3), 17, dtype=np.uint8)
        rendered = np.zeros((3, 4, 4), dtype=np.uint8)
        rendered[:, :, :3] = [100, 120, 140]
        rendered[:, :, 3] = 255
        visible = np.zeros((3, 4), dtype=bool)
        visible[1, 2] = True

        composite, visible_alpha = alpha_composite(frame, rendered, visible)

        outside = visible_alpha == 0
        np.testing.assert_array_equal(composite[outside], frame[outside])
        np.testing.assert_array_equal(composite[1, 2], [100, 120, 140])


if __name__ == "__main__":
    unittest.main()
