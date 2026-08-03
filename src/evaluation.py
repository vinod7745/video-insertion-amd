"""Evaluation focused on insertion identity, boundaries, and hard invariants."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class EvaluationReport:
    back_l1_assertion: float
    boundary_gradient_gap: float
    temporal_mask_iou: float
    object_area_coefficient_of_variation: float
    evaluable_background_fraction: float


def assert_background_invariant(
    source_bgr: np.ndarray,
    edited_bgr: np.ndarray,
    evaluation_background: np.ndarray,
    minimum_fraction: float = 0.05,
) -> float:
    selected = evaluation_background > 0
    fraction = float(np.count_nonzero(selected) / selected.size)
    if fraction < minimum_fraction:
        raise AssertionError(
            f"Only {fraction:.1%} of the frame is evaluable background; "
            f"at least {minimum_fraction:.1%} is required"
        )
    if not np.array_equal(source_bgr[selected], edited_bgr[selected]):
        difference = np.abs(
            source_bgr[selected].astype(np.int16) - edited_bgr[selected].astype(np.int16)
        )
        raise AssertionError(
            f"Background invariant failed: max={int(difference.max())}, mean={float(difference.mean()):.6f}"
        )
    return 0.0


def boundary_gradient_gap(frame_bgr: np.ndarray, object_mask: np.ndarray) -> float:
    """Measure the gradient discontinuity across the object boundary.

    This is a diagnostic quality measure, unlike Back-L1, which is an assertion.
    Lower values generally indicate a less abrupt seam.
    """
    binary = (object_mask > 0).astype(np.uint8)
    if np.count_nonzero(binary) == 0:
        return float("nan")
    kernel = np.ones((5, 5), np.uint8)
    inner = binary - cv2.erode(binary, kernel)
    outer = cv2.dilate(binary, kernel) - binary
    if np.count_nonzero(inner) == 0 or np.count_nonzero(outer) == 0:
        return float("nan")
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    inner_mean = lab[inner > 0].mean(axis=0)
    outer_mean = lab[outer > 0].mean(axis=0)
    return float(np.linalg.norm(inner_mean - outer_mean))


def _normalized_mask(mask: np.ndarray, size: int = 128) -> np.ndarray | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    crop = mask[int(ys.min()): int(ys.max()) + 1, int(xs.min()): int(xs.max()) + 1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST) > 0


def temporal_mask_metrics(masks: list[np.ndarray]) -> tuple[float, float]:
    normalized = [_normalized_mask(mask) for mask in masks]
    ious: list[float] = []
    areas: list[float] = []
    for value in normalized:
        if value is not None:
            areas.append(float(np.count_nonzero(value)))
    for left, right in pairwise(normalized):
        if left is None or right is None:
            continue
        intersection = np.count_nonzero(left & right)
        union = np.count_nonzero(left | right)
        ious.append(float(intersection / union) if union else 1.0)
    mean_iou = float(np.mean(ious)) if ious else float("nan")
    area_cv = float(np.std(areas) / max(np.mean(areas), 1e-8)) if areas else float("nan")
    return mean_iou, area_cv


def evaluate_frames(
    source_frames: list[np.ndarray],
    edited_frames: list[np.ndarray],
    object_masks: list[np.ndarray],
    evaluation_masks: list[np.ndarray],
) -> EvaluationReport:
    lengths = {len(source_frames), len(edited_frames), len(object_masks), len(evaluation_masks)}
    if len(lengths) != 1 or not source_frames:
        raise ValueError("Evaluation inputs must contain the same nonzero number of frames")
    back_values = [
        assert_background_invariant(source, edited, background)
        for source, edited, background in zip(source_frames, edited_frames, evaluation_masks)
    ]
    boundary_values = [
        boundary_gradient_gap(frame, mask)
        for frame, mask in zip(edited_frames, object_masks)
    ]
    boundary_values = [value for value in boundary_values if np.isfinite(value)]
    temporal_iou, area_cv = temporal_mask_metrics(object_masks)
    background_fraction = float(
        np.mean([np.count_nonzero(mask) / mask.size for mask in evaluation_masks])
    )
    return EvaluationReport(
        back_l1_assertion=max(back_values, default=0.0),
        boundary_gradient_gap=float(np.mean(boundary_values)) if boundary_values else float("nan"),
        temporal_mask_iou=temporal_iou,
        object_area_coefficient_of_variation=area_cv,
        evaluable_background_fraction=background_fraction,
    )


def read_video(path: Path, frame_limit: int | None = None) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while frame_limit is None or len(frames) < frame_limit:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return frames


def read_mask_sequence(directory: Path, count: int) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    for index in range(count):
        path = directory / f"{index:05d}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Missing evaluation mask: {path}")
        masks.append(mask)
    return masks


def evaluate_preencoding_manifest(
    composition_report_path: Path,
    object_mask_dir: Path,
    evaluation_mask_dir: Path,
    output_path: Path,
) -> Path:
    """Write run-level mask diagnostics without treating encoded pixels as invariant.

    Lossy H.264 changes decoded pixels. Exact Back-L1 is asserted inside the
    compositor before encoding and read from its report here.
    """
    composition = json.loads(composition_report_path.read_text())
    count = int(composition["frames_written"])
    object_masks = read_mask_sequence(object_mask_dir, count)
    evaluation_masks = read_mask_sequence(evaluation_mask_dir, count)
    temporal_iou, area_cv = temporal_mask_metrics(object_masks)
    payload: dict[str, Any] = {
        "back_l1": {
            "role": "invariant_assertion",
            "stage": "pre_encoding",
            "value": float(composition["max_back_l1_before_encoding"]),
            "passed": float(composition["max_back_l1_before_encoding"]) == 0.0,
        },
        "boundary": {
            "role": "quality_metric",
            "metric": "mean_lab_gradient_gap",
            "stage": "pre_encoding",
            "value": composition.get("mean_boundary_gradient_gap_before_encoding"),
            "note": "Lower is generally smoother; inspect boundary-ring artifacts as well.",
        },
        "temporal_mask_iou": temporal_iou,
        "object_area_coefficient_of_variation": area_cv,
        "mean_evaluable_background_fraction": float(
            np.mean([np.count_nonzero(mask) / mask.size for mask in evaluation_masks])
        ),
    }
    if not payload["back_l1"]["passed"]:
        raise AssertionError("Composition report contains a nonzero pre-encoding Back-L1")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    return output_path
