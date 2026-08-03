"""Hard-composite transparent Blender renders for geometry-only review."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--render-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reconstruction = np.load(args.reconstruction)
    frame_paths = [Path(str(item)) for item in reconstruction["frame_paths"]]
    rendered_paths = sorted((args.render_dir / "rgba").glob("frame_*.png"))
    if len(rendered_paths) != len(frame_paths):
        raise RuntimeError(
            f"Expected {len(frame_paths)} renders, found {len(rendered_paths)}"
        )

    tiles = []
    for index, (frame_path, rendered_path) in enumerate(
        zip(frame_paths, rendered_paths)
    ):
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        rendered = cv2.imread(str(rendered_path), cv2.IMREAD_UNCHANGED)
        if frame is None or rendered is None or rendered.shape[2] != 4:
            raise RuntimeError(f"Could not read frame/render pair {index}")
        frame = cv2.resize(frame, (rendered.shape[1], rendered.shape[0]))

        alpha = rendered[:, :, 3:4].astype(np.float32) / 255.0
        rgb = rendered[:, :, :3].astype(np.float32)
        composite = np.rint(rgb * alpha + frame.astype(np.float32) * (1 - alpha))
        composite = np.clip(composite, 0, 255).astype(np.uint8)

        outside = alpha[:, :, 0] == 0
        if not np.array_equal(composite[outside], frame[outside]):
            raise AssertionError(f"Back-L1 invariant failed for frame {index}")

        output_path = args.output_dir / f"frame_{index:02d}.jpg"
        cv2.imwrite(str(output_path), composite)
        cv2.putText(
            composite,
            f"Frame {index}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        tiles.append(composite)

    contact_sheet = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:10])])
    contact_path = args.output_dir / "render_contact_sheet.jpg"
    cv2.imwrite(str(contact_path), contact_sheet)
    print(f"Composited frames: {len(tiles)}")
    print("Back-L1 outside rendered alpha: 0 by construction")
    print(f"Contact sheet: {contact_path}")


if __name__ == "__main__":
    main()
