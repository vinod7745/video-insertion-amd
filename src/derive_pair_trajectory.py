"""Derive an explicit placement trajectory from an original/result video pair."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class DerivedTrajectory:
    output_path: Path
    preview_path: Path
    frames: int


def _largest_changed_box(
    source: np.ndarray,
    result: np.ndarray,
    threshold: int,
    min_y_ratio: float,
    min_area_ratio: float,
) -> tuple[float, float, float, float] | None:
    height, width = source.shape[:2]
    difference = np.max(cv2.absdiff(source, result), axis=2)
    mask = (difference >= threshold).astype(np.uint8) * 255
    mask[: round(height * min_y_ratio)] = 0
    kernel_size = max(5, round(min(height, width) * 0.02) | 1)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    minimum_area = height * width * min_area_ratio
    candidates: list[tuple[int, int, int, int, int]] = []
    for label in range(1, count):
        x, y, box_width, box_height, area = (int(value) for value in stats[label])
        if area >= minimum_area:
            candidates.append((area, x, y, box_width, box_height))
    if not candidates:
        return None
    _, x, y, box_width, box_height = max(candidates)
    return (
        x + box_width / 2.0,
        y + box_height / 2.0,
        float(box_width),
        float(box_height),
    )


def _median_smooth(values: list[tuple[float, float, float, float]]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    smoothed = np.empty_like(array)
    for index in range(len(array)):
        left = max(0, index - 2)
        right = min(len(array), index + 3)
        smoothed[index] = np.median(array[left:right], axis=0)
    return smoothed


def derive_trajectory(
    source_video: Path,
    published_result: Path,
    output_path: Path,
    preview_path: Path,
    max_frames: int | None = None,
    threshold: int = 35,
    min_y_ratio: float = 0.35,
    min_area_ratio: float = 0.004,
) -> DerivedTrajectory:
    source_cap = cv2.VideoCapture(str(source_video))
    result_cap = cv2.VideoCapture(str(published_result))
    if not source_cap.isOpened() or not result_cap.isOpened():
        raise RuntimeError("Could not open the original/result video pair")
    width = int(source_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(source_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (
        width != int(result_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        or height != int(result_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ):
        raise ValueError("Original and result videos have different dimensions")

    boxes: list[tuple[float, float, float, float]] = []
    source_frames: list[np.ndarray] = []
    frame_index = 0
    while max_frames is None or frame_index < max_frames:
        source_ok, source = source_cap.read()
        result_ok, result = result_cap.read()
        if not source_ok or not result_ok:
            break
        box = _largest_changed_box(
            source,
            result,
            threshold,
            min_y_ratio,
            min_area_ratio,
        )
        if box is None:
            if not boxes:
                raise RuntimeError(f"No inserted-object region found at frame {frame_index}")
            box = boxes[-1]
        boxes.append(box)
        source_frames.append(source)
        frame_index += 1
    source_cap.release()
    result_cap.release()
    if not boxes:
        raise RuntimeError("No synchronized frames decoded from the video pair")

    smoothed = _median_smooth(boxes)
    frames = [
        {
            "frame_index": index,
            "center_x": float(center_x),
            "center_y": float(center_y),
            "width": float(box_width),
            "height": float(box_height),
            "rotation_deg": 0.0,
            "visible": True,
        }
        for index, (center_x, center_y, box_width, box_height) in enumerate(smoothed)
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "version": 1,
                "coordinate_space": "source_pixels",
                "frame_size": [width, height],
                "source": "largest synchronized change in supplied original/result pair",
                "frames": frames,
            },
            indent=2,
        )
        + "\n"
    )

    sample_indices = sorted({0, len(source_frames) // 2, len(source_frames) - 1})
    preview_frames: list[np.ndarray] = []
    for index in sample_indices:
        preview = source_frames[index].copy()
        center_x, center_y, box_width, box_height = smoothed[index]
        x0, y0 = round(center_x - box_width / 2), round(center_y - box_height / 2)
        x1, y1 = round(center_x + box_width / 2), round(center_y + box_height / 2)
        cv2.rectangle(preview, (x0, y0), (x1, y1), (0, 0, 255), 8)
        cv2.putText(
            preview,
            f"frame {index}",
            (30, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            (0, 0, 255),
            4,
            cv2.LINE_AA,
        )
        preview_frames.append(preview)
    preview_sheet = np.concatenate(preview_frames, axis=1)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(preview_path), preview_sheet):
        raise RuntimeError(f"Could not write trajectory preview: {preview_path}")
    return DerivedTrajectory(output_path, preview_path, len(frames))


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--published-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    result = derive_trajectory(
        args.source,
        args.published_result,
        args.output,
        args.preview,
        max_frames=args.max_frames,
    )
    print(f"Trajectory: {result.output_path}")
    print(f"Preview: {result.preview_path}")
    print(f"Frames: {result.frames}")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
