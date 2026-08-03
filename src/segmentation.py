"""Anchor-object segmentation and confidence-aware mask propagation.

The deterministic functions in this module are always available. SAM2 and
Grounding DINO are optional adapters: when selected explicitly they fail with a
clear installation error; in ``auto`` mode the pipeline falls back to geometry
or frame differencing without pretending that model inference occurred.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class SegmentationConfig:
    mode: str = "auto"  # auto | sam2 | difference | provided
    model_id: str = "facebook/sam2.1-hiera-tiny"
    difference_threshold: float = 18.0
    confidence_threshold: float = 0.55
    min_area_ratio: float = 0.20
    max_area_ratio: float = 2.50
    edge_feather_px: float = 1.25


@dataclass(frozen=True)
class MaskConfidence:
    score: float
    area_ratio: float
    box_iou: float
    logit_score: float | None
    accepted: bool


@dataclass(frozen=True)
class PropagationResult:
    mask_dir: Path
    metadata_path: Path
    backend: str
    frames: int
    corrections: int


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def mask_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def box_iou(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if a is None or b is None:
        return 0.0
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    union += max(0.0, bx1 - bx0) * max(0.0, by1 - by0) - intersection
    return float(intersection / union) if union > 0 else 0.0


def score_mask(
    mask: np.ndarray,
    expected_mask: np.ndarray,
    config: SegmentationConfig,
    mean_positive_logit: float | None = None,
) -> MaskConfidence:
    area = int(np.count_nonzero(mask))
    expected_area = max(1, int(np.count_nonzero(expected_mask)))
    area_ratio = area / expected_area
    iou = box_iou(mask_box(mask), mask_box(expected_mask))
    area_score = min(area_ratio, 1.0 / max(area_ratio, 1e-8))
    logit_score = None
    if mean_positive_logit is not None:
        logit_score = float(1.0 / (1.0 + np.exp(-mean_positive_logit)))
    score = 0.55 * area_score + 0.45 * iou
    if logit_score is not None:
        score = 0.70 * score + 0.30 * logit_score
    accepted = (
        area > 0
        and config.min_area_ratio <= area_ratio <= config.max_area_ratio
        and score >= config.confidence_threshold
    )
    return MaskConfidence(float(score), float(area_ratio), float(iou), logit_score, accepted)


def mean_positive_logit(logits: np.ndarray) -> float:
    """Summarize SAM2 confidence in its native logit resolution."""
    values = np.asarray(logits, dtype=np.float32)
    positive = values[values > 0]
    return float(positive.mean()) if positive.size else -20.0


def _component_nearest_center(mask: np.ndarray, placement_mask: np.ndarray) -> np.ndarray:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    placement_box = mask_box(placement_mask)
    if placement_box is None:
        return np.zeros_like(mask)
    x0, y0, x1, y1 = placement_box
    center = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
    placement_area = max(1, np.count_nonzero(placement_mask))
    best_label = 0
    best_score = -np.inf
    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < max(12, placement_area * 0.002):
            continue
        distance = np.linalg.norm(centroids[label] - center)
        score = area - 0.35 * distance
        if score > best_score:
            best_label, best_score = label, score
    return ((labels == best_label).astype(np.uint8) * 255) if best_label else np.zeros_like(mask)


def segment_from_difference(
    source_bgr: np.ndarray,
    edited_bgr: np.ndarray,
    placement_mask: np.ndarray,
    config: SegmentationConfig | None = None,
) -> np.ndarray:
    """Segment the anchor object from a source/edited frame pair.

    This is the testable fallback, not a substitute for SAM2 on difficult
    diffusion edits. Only changes inside the placement mask are considered.
    """
    config = config or SegmentationConfig()
    if source_bgr.shape != edited_bgr.shape:
        raise ValueError("Source and edited anchor frames must have the same shape")
    if placement_mask.shape != source_bgr.shape[:2]:
        raise ValueError("Placement mask dimensions do not match the anchor frame")

    source_lab = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    edited_lab = cv2.cvtColor(edited_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    difference = np.linalg.norm(edited_lab - source_lab, axis=2)
    selected = difference[placement_mask > 0]
    if selected.size == 0:
        raise ValueError("Placement mask is empty")
    nonzero = selected[selected > 1.0]
    if nonzero.size == 0:
        raise RuntimeError("Anchor edit contains no detectable object change")
    adaptive = float(np.percentile(nonzero, 45.0))
    threshold = max(config.difference_threshold, adaptive)
    mask = ((difference >= threshold) & (placement_mask > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = _component_nearest_center(mask, placement_mask)
    if np.count_nonzero(mask) == 0:
        raise RuntimeError("Difference segmentation produced an empty object mask")
    return mask


class Sam2ImageSegmenter:
    def __init__(self, model_id: str, device: str = "cuda") -> None:
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError("SAM2 is not installed; use mode=difference or install the optional SAM2 dependency") from exc
        self.predictor = SAM2ImagePredictor.from_pretrained(model_id)
        if hasattr(self.predictor, "model"):
            self.predictor.model.to(device)
        elif hasattr(self.predictor, "to"):
            self.predictor.to(device)
        self.device = device

    def segment(self, frame_bgr: np.ndarray, box: Sequence[float]) -> tuple[np.ndarray, float]:
        self.predictor.set_image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        masks, scores, logits = self.predictor.predict(
            box=np.asarray(box, dtype=np.float32),
            multimask_output=True,
        )
        index = int(np.argmax(scores))
        mask = masks[index].astype(np.uint8) * 255
        mean_logit = mean_positive_logit(logits[index])
        return mask, mean_logit


class GroundedSamResegmenter:
    """Grounding DINO box proposal followed by SAM2 image segmentation."""

    def __init__(
        self,
        prompt: str,
        sam2_model_id: str,
        device: str = "cuda",
        grounding_model_id: str = "IDEA-Research/grounding-dino-tiny",
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Grounding DINO fallback requires torch and transformers") from exc
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(grounding_model_id)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(grounding_model_id).to(device).eval()
        self.segmenter = Sam2ImageSegmenter(sam2_model_id, device)
        self.prompt = prompt.strip().lower().rstrip(".") + "."
        self.device = device

    def _boxes(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
        from PIL import Image

        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=image, text=self.prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.detector(**inputs)
        kwargs = {
            "box_threshold": 0.25,
            "text_threshold": 0.20,
            "target_sizes": [image.size[::-1]],
        }
        try:
            result = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, **kwargs
            )[0]
        except TypeError:
            # Compatibility with older transformers releases.
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=kwargs["box_threshold"],
                text_threshold=kwargs["text_threshold"],
                target_sizes=kwargs["target_sizes"],
            )[0]
        order = self.torch.argsort(result["scores"], descending=True)
        return [tuple(float(value) for value in result["boxes"][index].tolist()) for index in order]

    def segment(
        self,
        frame_bgr: np.ndarray,
        expected_mask: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        expected_box = mask_box(expected_mask)
        candidates = self._boxes(frame_bgr)
        if not candidates:
            raise RuntimeError("Grounding DINO found no object candidate")
        box = max(candidates, key=lambda candidate: box_iou(candidate, expected_box))
        return self.segmenter.segment(frame_bgr, box)


def segment_anchor(
    source_bgr: np.ndarray,
    edited_bgr: np.ndarray,
    placement_mask: np.ndarray,
    config: SegmentationConfig | None = None,
    prompt: str = "object",
    device: str = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    config = config or SegmentationConfig()
    if config.mode not in {"auto", "sam2", "difference", "provided"}:
        raise ValueError("Segmentation mode must be auto, sam2, difference, or provided")
    expected = placement_mask
    errors: list[str] = []
    if config.mode in {"auto", "sam2"}:
        try:
            segmenter = Sam2ImageSegmenter(config.model_id, device)
            box = mask_box(placement_mask)
            if box is None:
                raise ValueError("Placement mask is empty")
            mask, mean_logit = segmenter.segment(edited_bgr, box)
            mask = cv2.bitwise_and(mask, placement_mask)
            confidence = score_mask(mask, expected, config, mean_logit)
            if confidence.accepted:
                return mask, {"backend": "sam2", "confidence": asdict(confidence), "errors": errors}
            errors.append(f"SAM2 anchor mask rejected: {asdict(confidence)}")
        except Exception as exc:
            errors.append(f"SAM2 unavailable or failed: {exc}")
            if config.mode == "sam2":
                raise

    mask = segment_from_difference(source_bgr, edited_bgr, placement_mask, config)
    confidence = score_mask(mask, expected, config)
    return mask, {
        "backend": "difference",
        "confidence": asdict(confidence),
        "errors": errors,
        "prompt": prompt,
    }


def extract_anchor_rgba(
    edited_bgr: np.ndarray,
    object_mask: np.ndarray,
    output_path: Path,
    feather_px: float = 1.25,
    padding: int = 8,
) -> Path:
    box = mask_box(object_mask)
    if box is None:
        raise ValueError("Cannot extract an object from an empty anchor mask")
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0 - padding), max(0, y0 - padding)
    x1, y1 = min(edited_bgr.shape[1], x1 + padding), min(edited_bgr.shape[0], y1 + padding)
    binary = (object_mask > 0).astype(np.uint8)
    if feather_px > 0:
        inside = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
        alpha = np.clip(inside / feather_px, 0.0, 1.0)
    else:
        alpha = binary.astype(np.float32)
    rgba = np.dstack([edited_bgr, np.rint(alpha * 255.0).astype(np.uint8)])
    cropped = rgba[y0:y1, x0:x1]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), cropped):
        raise RuntimeError(f"Could not write anchor-derived RGBA asset: {output_path}")
    return output_path


def _read_video_frames(video_path: Path, max_frames: int | None = None) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    while max_frames is None or len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    return frames


def _load_expected_masks(directory: Path, count: int) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    for index in range(count):
        path = directory / f"{index:05d}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Missing expected object mask: {path}")
        masks.append(mask)
    return masks


def propagate_object_masks(
    edited_video: Path,
    anchor_mask: np.ndarray,
    expected_mask_dir: Path,
    output_dir: Path,
    config: SegmentationConfig | None = None,
    prompt: str = "object",
    device: str = "cuda",
) -> PropagationResult:
    """Propagate the edited-anchor mask with SAM2 and re-segment on confidence drop.

    In ``auto`` mode, unavailable SAM2 falls back to the exact geometric masks
    emitted by the compositor. This keeps the core runnable and records the
    backend honestly in metadata.
    """
    config = config or SegmentationConfig()
    frames = _read_video_frames(edited_video)
    expected = _load_expected_masks(expected_mask_dir, len(frames))
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    corrections = 0

    if config.mode in {"difference", "provided"}:
        backend = "geometry"
        propagated = expected
    else:
        try:
            from sam2.sam2_video_predictor import SAM2VideoPredictor

            predictor = SAM2VideoPredictor.from_pretrained(config.model_id).to(device)
            with tempfile.TemporaryDirectory(prefix="video-insertion-sam2-") as directory:
                frame_dir = Path(directory)
                for index, frame in enumerate(frames):
                    cv2.imwrite(str(frame_dir / f"{index:05d}.jpg"), frame)
                state = predictor.init_state(video_path=str(frame_dir))
                predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=anchor_mask.astype(bool))
                propagated_by_index: dict[int, np.ndarray] = {}
                resegmenter: GroundedSamResegmenter | Sam2ImageSegmenter | None = None
                for frame_index, _, mask_logits in predictor.propagate_in_video(state):
                    if frame_index >= len(frames):
                        break
                    index = int(frame_index)
                    logits = mask_logits[0, 0].detach().float().cpu().numpy()
                    mask = (logits > 0).astype(np.uint8) * 255
                    mean_logit = mean_positive_logit(logits)
                    expected_mask = expected[index]
                    confidence = score_mask(mask, expected_mask, config, mean_logit)
                    corrected = False
                    if not confidence.accepted:
                        try:
                            if resegmenter is None:
                                try:
                                    resegmenter = GroundedSamResegmenter(prompt, config.model_id, device)
                                except Exception:  # noqa: BLE001 - optional detector fallback
                                    resegmenter = Sam2ImageSegmenter(config.model_id, device)
                            if isinstance(resegmenter, GroundedSamResegmenter):
                                mask, mean_logit = resegmenter.segment(frames[index], expected_mask)
                            else:
                                expected_box = mask_box(expected_mask)
                                if expected_box is None:
                                    raise RuntimeError("Expected geometric mask is empty")
                                mask, mean_logit = resegmenter.segment(frames[index], expected_box)
                            confidence = score_mask(mask, expected_mask, config, mean_logit)
                            if confidence.accepted:
                                # Inject the correction immediately so subsequent
                                # propagation frames can use it.
                                predictor.add_new_mask(
                                    state, frame_idx=index, obj_id=1, mask=mask.astype(bool)
                                )
                                corrections += 1
                                corrected = True
                            else:
                                mask = expected_mask
                        except Exception as exc:  # noqa: BLE001 - per-frame geometry fallback
                            records.append({"frame_index": index, "resegment_error": str(exc)})
                            mask = expected_mask
                    propagated_by_index[index] = mask
                    records.append(
                        {
                            "frame_index": index,
                            "confidence": asdict(confidence),
                            "corrected": corrected,
                        }
                    )
                propagated = []
                for index, expected_mask in enumerate(expected):
                    if index not in propagated_by_index:
                        records.append(
                            {"frame_index": index, "status": "missing_from_tracker_geometry_fallback"}
                        )
                    propagated.append(propagated_by_index.get(index, expected_mask))
            backend = "sam2"
        except Exception as exc:
            if config.mode == "sam2":
                raise RuntimeError(f"SAM2 propagation failed: {exc}") from exc
            backend = "geometry_fallback"
            propagated = expected
            records.append({"fallback_reason": str(exc)})

    for index, mask in enumerate(propagated):
        path = output_dir / f"{index:05d}.png"
        if not cv2.imwrite(str(path), mask):
            raise RuntimeError(f"Could not write propagated object mask: {path}")
    metadata_path = output_dir / "propagation.json"
    _write_json(
        metadata_path,
        {
            "backend": backend,
            "frames": len(propagated),
            "corrections": corrections,
            "config": asdict(config),
            "records": records,
        },
    )
    return PropagationResult(output_dir, metadata_path, backend, len(propagated), corrections)
