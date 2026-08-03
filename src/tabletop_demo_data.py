"""Reproduce the tabletop camera-pan example from the reference Colab notebook."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class TabletopDemoPaths:
    video: Path
    trajectory: Path
    preview: Path


def _wood_texture(height: int, width: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 6 * np.pi, width)
    grain = (
        np.sin(x[None, :] * (1 + 0.15 * rng.standard_normal((height, 1)))) * 12
    ).astype(np.float32)
    noise = cv2.GaussianBlur(
        rng.standard_normal((height, width)).astype(np.float32) * 10,
        (0, 0),
        3,
    )
    base = np.stack(
        [
            150 + grain + noise,
            105 + grain * 0.8 + noise,
            70 + grain * 0.6 + noise,
        ],
        axis=-1,
    )
    return np.clip(base, 0, 255).astype(np.uint8)


def create_tabletop_demo(
    root: Path,
    frame_count: int = 24,
    fps: float = 12.0,
    pan_px: int = 120,
) -> TabletopDemoPaths:
    width, height = 640, 384
    root.mkdir(parents=True, exist_ok=True)
    video_path = root / "tabletop_input.mp4"
    trajectory_path = root / "trajectory.json"
    preview_path = root / "placement_preview.png"

    scene_width = width + pan_px
    scene = np.zeros((height * 2, scene_width, 3), np.uint8)
    wall = np.linspace(190, 150, height)[:, None, None] * np.ones(
        (1, scene_width, 3)
    )
    wall[..., 2] *= 0.96
    scene[:height] = np.clip(wall, 0, 255).astype(np.uint8)
    scene[height:] = _wood_texture(height, scene_width)

    # The framed picture is part of the source. This fixture inserts one object
    # inside the tabletop placement region and leaves the wall unchanged.
    cv2.rectangle(
        scene,
        (int(scene_width * 0.55), int(height * 0.15)),
        (int(scene_width * 0.75), int(height * 0.55)),
        (60, 50, 45),
        -1,
    )
    cv2.rectangle(
        scene,
        (int(scene_width * 0.57), int(height * 0.18)),
        (int(scene_width * 0.73), int(height * 0.52)),
        (140, 160, 190),
        -1,
    )
    cv2.line(scene, (0, height + 4), (scene_width, height + 4), (200, 170, 130), 3)

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open demo video writer: {video_path}")

    placement_box = (192, 207, 352, 353)
    box_width = placement_box[2] - placement_box[0]
    box_height = placement_box[3] - placement_box[1]
    center_y = (placement_box[1] + placement_box[3]) / 2
    trajectory_frames: list[dict[str, float | int | bool]] = []
    preview_frame: np.ndarray | None = None

    for index in range(frame_count):
        offset = round(pan_px * index / max(1, frame_count - 1))
        frame = scene[height // 2 : height // 2 + height, offset : offset + width].copy()
        frame_noise = np.random.default_rng(index).standard_normal(frame.shape) * 1.5
        frame = np.clip(frame.astype(np.float32) + frame_noise, 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        center_x = (placement_box[0] + placement_box[2]) / 2 - offset
        trajectory_frames.append(
            {
                "frame_index": index,
                "center_x": center_x,
                "center_y": center_y,
                "width": box_width,
                "height": box_height,
                "rotation_deg": 0.0,
                "visible": True,
            }
        )
        if index == 0:
            preview_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    writer.release()
    trajectory_path.write_text(
        json.dumps(
            {
                "version": 1,
                "coordinate_space": "source_pixels",
                "frame_size": [width, height],
                "frames": trajectory_frames,
            },
            indent=2,
        )
        + "\n"
    )

    assert preview_frame is not None
    cv2.rectangle(
        preview_frame,
        placement_box[:2],
        placement_box[2:],
        (0, 0, 255),
        3,
    )
    if not cv2.imwrite(str(preview_path), preview_frame):
        raise RuntimeError(f"Could not write placement preview: {preview_path}")

    return TabletopDemoPaths(video_path, trajectory_path, preview_path)


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo_tabletop"))
    args = parser.parse_args()
    paths = create_tabletop_demo(args.output_dir)
    print(f"Video: {paths.video}")
    print(f"Trajectory: {paths.trajectory}")
    print(f"Placement preview: {paths.preview}")
    print('Object prompt: "a red ceramic coffee mug"')
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
