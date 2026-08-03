"""Create a weight-free train/car fixture for placement and occlusion testing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class DemoPaths:
    video: Path
    car_asset: Path
    host_masks: Path
    occluder_masks: Path


def _car_asset(path: Path) -> None:
    image = np.zeros((90, 150, 4), np.uint8)
    cv2.ellipse(image, (75, 48), (62, 30), 0, 0, 360, (35, 35, 220, 255), -1)
    cv2.rectangle(image, (43, 21), (107, 57), (50, 65, 235, 255), -1)
    cv2.rectangle(image, (54, 28), (96, 49), (165, 190, 220, 255), -1)
    for x in (30, 120):
        cv2.circle(image, (x, 67), 10, (15, 15, 15, 255), -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write demo car asset: {path}")


def create_demo(root: Path, frame_count: int = 36, fps: float = 18.0) -> DemoPaths:
    width, height = 640, 360
    root.mkdir(parents=True, exist_ok=True)
    host_dir = root / "host_masks"
    occluder_dir = root / "occluder_masks"
    host_dir.mkdir(parents=True, exist_ok=True)
    occluder_dir.mkdir(parents=True, exist_ok=True)
    video_path = root / "input_train.mp4"
    asset_path = root / "car_rgba.png"
    _car_asset(asset_path)

    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open demo video writer: {video_path}")

    rng = np.random.default_rng(42)
    texture = rng.normal(0, 8, (height, width)).astype(np.float32)
    for index in range(frame_count):
        frame = np.zeros((height, width, 3), np.uint8)
        frame[:115] = (180, 205, 225)
        frame[115:] = (112, 118, 120)
        textured = np.clip(frame.astype(np.float32) + texture[..., None], 0, 255)
        frame = textured.astype(np.uint8)

        # Road markings make global motion and placement visually inspectable.
        for x in range(-100, width + 100, 120):
            cv2.line(frame, (x, 275), (x + 70, 275), (210, 210, 210), 5)
        cv2.line(frame, (0, 225), (width, 225), (70, 70, 70), 4)

        train_x = 40 + index * 8
        train_box = (train_x, 105, train_x + 220, 200)
        host = np.zeros((height, width), np.uint8)
        cv2.rectangle(host, train_box[:2], train_box[2:], 255, -1)
        cv2.rectangle(frame, train_box[:2], train_box[2:], (55, 75, 175), -1)
        cv2.rectangle(frame, (train_x + 15, 122), (train_x + 205, 155), (185, 205, 220), -1)
        for wheel_x in (train_x + 38, train_x + 110, train_x + 182):
            cv2.circle(frame, (wheel_x, 199), 13, (25, 25, 25), -1)
        for window_x in range(train_x + 30, train_x + 190, 48):
            cv2.rectangle(frame, (window_x, 126), (window_x + 26, 149), (215, 225, 225), -1)

        writer.write(frame)
        cv2.imwrite(str(host_dir / f"{index:05d}.png"), host)
        # The train is also the foreground occluder. The car's top edge passes
        # behind it, proving that visibility is mask algebra, not prompt magic.
        cv2.imwrite(str(occluder_dir / f"{index:05d}.png"), host)
    writer.release()
    return DemoPaths(video_path, asset_path, host_dir, occluder_dir)


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo"))
    args = parser.parse_args()
    paths = create_demo(args.output_dir)
    print(f"Video: {paths.video}")
    print(f"Asset: {paths.car_asset}")
    print(f"Host masks: {paths.host_masks}")
    print(f"Occluder masks: {paths.occluder_masks}")
    print("Suggested placement: --center 0.359 0.569 --size 0.109 0.117")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
