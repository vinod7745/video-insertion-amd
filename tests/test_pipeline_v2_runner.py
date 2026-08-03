import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.pipeline_v2.run_world_pipeline import (
    PipelinePaths,
    completed_contracts,
    validate_inputs,
)
from src.pipeline_v2.generate_text_asset import validate_generated_glb
from src.pipeline_v2.track_sam2_foreground import union_logit_masks


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class PipelineV2RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = self.root / "input.mp4"
        self.video.touch()
        frames = np.array([str(self.root / f"frame_{i:04d}.jpg") for i in (0, 2)])
        self.reconstruction = self.root / "reconstruction.npz"
        np.savez(
            self.reconstruction,
            camera_poses=np.repeat(np.eye(4)[None], 2, axis=0),
            intrinsics=np.repeat(np.eye(3)[None], 2, axis=0),
            frame_paths=frames,
            depths=np.ones((2, 12, 16), dtype=np.float32),
        )
        self.plane = self.root / "plane.json"
        self.plane.write_text(json.dumps({"normal": [0, -1, 0], "offset": 1.0}))
        self.asset = self.root / "asset.glb"
        self.asset.write_bytes(b"glTF")

    def tearDown(self):
        self.temp.cleanup()

    def args(self, **overrides):
        values = dict(
            video=self.video,
            reconstruction=self.reconstruction,
            plane=self.plane,
            asset=self.asset,
            prompt=None,
            asset_seed=1425,
            asset_guidance_scale=15.0,
            asset_karras_steps=64,
            anchor_u=0.3,
            anchor_v=0.8,
            object_width=1.5,
            cycles_samples=8,
            foreground_mask_dir=None,
            keyframe_ordering=None,
            foreground_box=[[0.1, 0.1, 0.4, 0.9]],
        )
        values.update(overrides)
        return Namespace(**values)

    def test_validates_geometry_inputs_and_foreground_contract(self):
        with patch(
            "src.pipeline_v2.run_world_pipeline.video_metadata",
            return_value=(3, 8.0, 64, 48),
        ):
            self.assertEqual(validate_inputs(self.args()), (3, 2))
            with self.assertRaisesRegex(RuntimeError, "foreground-box"):
                validate_inputs(self.args(foreground_box=None))
            with self.assertRaisesRegex(RuntimeError, "supplied together"):
                validate_inputs(
                    self.args(foreground_mask_dir=self.root, keyframe_ordering=None)
                )

    def test_completed_contracts_require_exact_frame_counts(self):
        paths = PipelinePaths(self.root / "run")
        paths.root.mkdir()
        np.savez(paths.timeline, camera_poses=np.repeat(np.eye(4)[None], 3, axis=0))
        for directory in (
            paths.tracking / "full_masks",
            paths.tracking / "selected_masks",
            paths.keyframe_render / "rgba",
            paths.keyframe_render / "depth",
            paths.full_render / "rgba",
        ):
            directory.mkdir(parents=True)
        for index in range(3):
            (paths.tracking / "full_masks" / f"{index:05d}.png").touch()
            (paths.full_render / "rgba" / f"frame_{index:05d}.png").touch()
        for index in range(2):
            (paths.tracking / "selected_masks" / f"frame_{index:02d}.png").touch()
            (paths.keyframe_render / "rgba" / f"frame_{index:05d}.png").touch()
            (paths.keyframe_render / "depth" / f"frame_{index:05d}.exr").touch()
        (paths.tracking / "tracking_manifest.json").write_text(
            json.dumps({"frame_count": 3})
        )
        (paths.keyframe_render / "render_manifest.json").write_text(
            json.dumps({"frame_count": 2})
        )
        (paths.ordering).mkdir()
        (paths.ordering / "semantic_composite_manifest.json").write_text(
            json.dumps({"frames": [{"frame": 0}, {"frame": 1}]})
        )
        (paths.full_render / "render_manifest.json").write_text(
            json.dumps({"frame_count": 3})
        )
        paths.final_video.touch()
        paths.final_video.with_suffix(".json").write_text(
            json.dumps(
                {
                    "frames": [
                        {"frame": index, "back_l1_outside_visible_alpha": 0.0}
                        for index in range(3)
                    ]
                }
            )
        )

        self.assertTrue(all(completed_contracts(paths, 3, 2).values()))
        (paths.tracking / "full_masks" / "00002.png").unlink()
        self.assertFalse(completed_contracts(paths, 3, 2)["tracking"])

    def test_multiple_sam2_objects_are_unioned(self):
        logits = FakeTensor(
            [
                [[[1.0, -1.0], [-1.0, -1.0]]],
                [[[-1.0, -1.0], [-1.0, 3.0]]],
            ]
        )
        mask, score = union_logit_masks(logits)
        np.testing.assert_array_equal(mask, [[True, False], [False, True]])
        self.assertAlmostEqual(score, 2.0)

    def test_generated_glb_contract_rejects_missing_or_tiny_files(self):
        output = self.root / "generated.glb"
        with self.assertRaisesRegex(RuntimeError, "missing or invalid"):
            validate_generated_glb(output)
        output.write_bytes(b"tiny")
        with self.assertRaisesRegex(RuntimeError, "missing or invalid"):
            validate_generated_glb(output)
        output.write_bytes(b"g" * 256)
        validate_generated_glb(output)


if __name__ == "__main__":
    unittest.main()
