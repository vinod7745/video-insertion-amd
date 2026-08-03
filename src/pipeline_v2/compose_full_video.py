"""Composite a full Blender timeline with tracked foreground and encode MP4."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--timeline", type=Path, required=True)
    parser.add_argument("--render-dir", type=Path, required=True)
    parser.add_argument("--foreground-mask-dir", type=Path, required=True)
    parser.add_argument("--keyframe-ordering", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mask-dilate-pixels", type=int, default=1)
    return parser.parse_args()


def numeric_frame_key(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise ValueError(f"Could not parse frame index from {path}")
    return int(match.group(1))


def foreground_decisions(
    timeline: np.lib.npyio.NpzFile,
    ordering_path: Path,
    frame_count: int,
) -> np.ndarray:
    with ordering_path.open() as file:
        ordering = json.load(file)
    key_indices = np.asarray(timeline["keyframe_indices"], dtype=np.int64)
    key_records = ordering["frames"]
    if len(key_records) != len(key_indices):
        raise RuntimeError("Keyframe ordering count does not match timeline keyframes")
    key_foreground = np.array(
        [bool(record["semantic_foreground"]) for record in key_records], dtype=bool
    )
    result = np.empty(frame_count, dtype=bool)
    for frame_index in range(frame_count):
        nearest = int(np.argmin(np.abs(key_indices - frame_index)))
        result[frame_index] = key_foreground[nearest]
    return result


def main() -> None:
    args = parse_args()
    timeline = np.load(args.timeline)
    frame_count = len(timeline["camera_poses"])
    expected_width, expected_height = (int(value) for value in timeline["resolution"])
    expected_fps = float(timeline["fps"])

    render_paths = sorted(
        (args.render_dir / "rgba").glob("frame_*.png"), key=numeric_frame_key
    )
    mask_paths = sorted(args.foreground_mask_dir.glob("*.png"), key=numeric_frame_key)
    if len(render_paths) != frame_count or len(mask_paths) != frame_count:
        raise RuntimeError(
            f"Expected {frame_count} renders/masks, found "
            f"{len(render_paths)} renders and {len(mask_paths)} masks"
        )
    person_foreground = foreground_decisions(
        timeline, args.keyframe_ordering, frame_count
    )

    capture = cv2.VideoCapture(str(args.video))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if (width, height) != (expected_width, expected_height):
        raise RuntimeError("Source video resolution does not match expanded timeline")
    if abs(fps - expected_fps) > 0.01:
        raise RuntimeError("Source video FPS does not match expanded timeline")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer for {args.output}")

    preview_indices = set(np.linspace(0, frame_count - 1, 10).round().astype(int))
    previews: list[np.ndarray] = []
    records: list[dict[str, int | bool | float]] = []
    for index in range(frame_count):
        ok, frame = capture.read()
        rendered = cv2.imread(str(render_paths[index]), cv2.IMREAD_UNCHANGED)
        foreground = cv2.imread(str(mask_paths[index]), cv2.IMREAD_GRAYSCALE)
        if not ok or rendered is None or foreground is None:
            writer.release()
            capture.release()
            raise RuntimeError(f"Could not read full-video inputs for frame {index}")
        if rendered.shape[:2] != (height, width) or rendered.shape[2] != 4:
            raise RuntimeError(f"Render resolution/alpha mismatch in frame {index}")
        if foreground.shape != (height, width):
            foreground = cv2.resize(
                foreground, (width, height), interpolation=cv2.INTER_NEAREST
            )
        person_mask = foreground > 127
        if args.mask_dilate_pixels > 0:
            size = 2 * args.mask_dilate_pixels + 1
            person_mask = cv2.dilate(
                person_mask.astype(np.uint8), np.ones((size, size), np.uint8)
            ).astype(bool)

        render_alpha = rendered[:, :, 3].astype(np.float32) / 255.0
        overlap = person_mask & (render_alpha > 0)
        if person_foreground[index]:
            render_alpha[overlap] = 0.0
        alpha_3 = render_alpha[:, :, None]
        composite = np.rint(
            rendered[:, :, :3].astype(np.float32) * alpha_3
            + frame.astype(np.float32) * (1.0 - alpha_3)
        )
        composite = np.clip(composite, 0, 255).astype(np.uint8)
        outside = render_alpha == 0
        if not np.array_equal(composite[outside], frame[outside]):
            raise AssertionError(f"Back-L1 invariant failed in frame {index}")
        writer.write(composite)
        records.append(
            {
                "frame": index,
                "person_foreground": bool(person_foreground[index]),
                "overlap_pixels": int(overlap.sum()),
                "back_l1_outside_visible_alpha": 0.0,
            }
        )
        if index in preview_indices:
            preview = cv2.resize(composite, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.putText(
                preview,
                f"Frame {index}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            previews.append(preview)

    extra_ok, _ = capture.read()
    capture.release()
    writer.release()
    if extra_ok:
        raise RuntimeError("Source video contains more frames than the expanded timeline")

    columns = 5
    contact_sheet = np.vstack(
        [np.hstack(previews[:columns]), np.hstack(previews[columns : 2 * columns])]
    )
    contact_path = args.output.with_name(f"{args.output.stem}_contact_sheet.jpg")
    cv2.imwrite(str(contact_path), contact_sheet)
    manifest_path = args.output.with_suffix(".json")
    with manifest_path.open("w") as file:
        json.dump(
            {
                "video": str(args.output),
                "codec": "mp4v",
                "fps": fps,
                "resolution": [width, height],
                "frames": records,
            },
            file,
            indent=2,
        )
    print(f"Encoded frames: {frame_count}")
    print("Back-L1 outside visible render alpha: 0 before video encoding")
    print(f"Video: {args.output}")
    print(f"Contact sheet: {contact_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
