"""Create a clean RGBA object asset from a generated chroma-background image."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class MaskingConfig:
    background_threshold: float = 18.0
    soft_edge_width: float = 34.0
    edge_blur_sigma: float = 0.65
    crop_padding: int = 10
    min_foreground_coverage: float = 0.01
    max_foreground_coverage: float = 0.90
    despill: bool = True


@dataclass(frozen=True)
class MaskingResult:
    rgba_path: Path
    alpha_mask_path: Path
    metadata_path: Path
    foreground_coverage: float
    crop_box: tuple[int, int, int, int]
    key_color_bgr: tuple[int, int, int]


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _border_pixels(image_bgr: np.ndarray, border: int) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    channels = image_bgr.shape[2] if image_bgr.ndim == 3 else 1
    border = max(1, min(border, height // 4, width // 4))
    return np.concatenate(
        [
            image_bgr[:border].reshape(-1, channels),
            image_bgr[-border:].reshape(-1, channels),
            image_bgr[border:-border, :border].reshape(-1, channels),
            image_bgr[border:-border, -border:].reshape(-1, channels),
        ],
        axis=0,
    )


def estimate_key_color(image_bgr: np.ndarray) -> tuple[int, int, int]:
    border = max(2, round(min(image_bgr.shape[:2]) * 0.03))
    median = np.median(_border_pixels(image_bgr, border), axis=0)
    return tuple(round(value) for value in median)


def _despill(image_bgr: np.ndarray, alpha: np.ndarray, key_color: tuple[int, int, int]) -> np.ndarray:
    result = image_bgr.astype(np.float32).copy()
    dominant = int(np.argmax(np.asarray(key_color)))
    other = [index for index in range(3) if index != dominant]
    neutral_limit = np.maximum(result[:, :, other[0]], result[:, :, other[1]]) * 1.04
    corrected = np.minimum(result[:, :, dominant], neutral_limit)
    # The prompt explicitly disallows the key color on the object, so remove
    # spill even where reflected green became fully opaque in the generation.
    result[:, :, dominant] = corrected
    return np.clip(result, 0, 255).astype(np.uint8)


def create_chroma_alpha(
    image_bgr: np.ndarray,
    config: MaskingConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    config = config or MaskingConfig()
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a BGR image with three channels")

    key_color = estimate_key_color(image_bgr)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    key_pixel = np.uint8([[list(key_color)]])
    key_lab = cv2.cvtColor(key_pixel, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    distance = np.linalg.norm(lab - key_lab, axis=2)

    border = max(2, round(min(image_bgr.shape[:2]) * 0.03))
    border_distance = _border_pixels(distance[:, :, None], border).reshape(-1)
    adaptive_low = max(config.background_threshold, float(np.percentile(border_distance, 99.5)) + 2.0)
    adaptive_high = adaptive_low + config.soft_edge_width

    # The generation prompt forbids the chroma color on the object, so apply
    # color-distance matting globally. This also removes enclosed background
    # visible through windows, handles, and other holes in the silhouette.
    alpha = np.clip((distance - adaptive_low) / max(1e-6, adaptive_high - adaptive_low), 0.0, 1.0)

    # Color distance alone misses dark reflections of the chroma background.
    # Hue-based suppression removes those reflections without deleting neutral
    # glass or chrome; the generation prompt guarantees the object is not green.
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    key_hsv = cv2.cvtColor(key_pixel, cv2.COLOR_BGR2HSV).astype(np.float32)[0, 0]
    hue_distance = np.abs(hsv[:, :, 0] - key_hsv[0])
    hue_distance = np.minimum(hue_distance, 180.0 - hue_distance)
    hue_alpha = np.clip((hue_distance - 8.0) / 14.0, 0.0, 1.0)
    saturated = hsv[:, :, 1] >= 70.0
    alpha = np.minimum(alpha, np.where(saturated, hue_alpha, 1.0))
    if config.edge_blur_sigma > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), config.edge_blur_sigma)
    alpha = np.clip(alpha, 0.0, 1.0)

    foreground = alpha > 0.05
    coverage = float(np.count_nonzero(foreground) / foreground.size)
    if not config.min_foreground_coverage <= coverage <= config.max_foreground_coverage:
        raise ValueError(
            f"Foreground coverage {coverage:.1%} is outside the allowed range "
            f"[{config.min_foreground_coverage:.1%}, {config.max_foreground_coverage:.1%}]. "
            "Regenerate with a flatter, more uniform chroma background."
        )

    foreground_bgr = _despill(image_bgr, alpha, key_color) if config.despill else image_bgr.copy()
    alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    rgba = np.dstack([foreground_bgr, alpha_u8])
    metadata = {
        "key_color_bgr": list(key_color),
        "background_threshold": adaptive_low,
        "foreground_threshold": adaptive_high,
        "foreground_coverage": coverage,
    }
    return rgba, metadata


def _crop_rgba(rgba: np.ndarray, padding: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > 2)
    if len(xs) == 0:
        raise ValueError("Masking produced an empty object")
    height, width = alpha.shape
    x0 = max(0, int(xs.min()) - padding)
    y0 = max(0, int(ys.min()) - padding)
    x1 = min(width, int(xs.max()) + 1 + padding)
    y1 = min(height, int(ys.max()) + 1 + padding)
    return rgba[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


def prepare_object_asset(
    input_path: Path,
    output_path: Path,
    config: MaskingConfig | None = None,
) -> MaskingResult:
    config = config or MaskingConfig()
    image = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not decode object image: {input_path}")

    if image.ndim == 3 and image.shape[2] == 4 and np.any(image[:, :, 3] < 255):
        rgba = image.copy()
        coverage = float(np.count_nonzero(rgba[:, :, 3] > 12) / rgba[:, :, 3].size)
        if not config.min_foreground_coverage <= coverage <= config.max_foreground_coverage:
            raise ValueError(
                f"RGBA foreground coverage {coverage:.1%} is outside the allowed range "
                f"[{config.min_foreground_coverage:.1%}, {config.max_foreground_coverage:.1%}]"
            )
        metadata: dict[str, Any] = {
            "source": "existing_alpha",
            "foreground_coverage": coverage,
            "key_color_bgr": [0, 0, 0],
        }
    else:
        image_bgr = image[:, :, :3] if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        rgba, metadata = create_chroma_alpha(image_bgr, config)
        coverage = float(metadata["foreground_coverage"])

    cropped, crop_box = _crop_rgba(rgba, config.crop_padding)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), cropped):
        raise RuntimeError(f"Could not write RGBA object asset: {output_path}")

    alpha_path = output_path.with_name(output_path.stem + "_alpha.png")
    if not cv2.imwrite(str(alpha_path), cropped[:, :, 3]):
        raise RuntimeError(f"Could not write alpha mask: {alpha_path}")
    metadata_path = output_path.with_suffix(".json")
    payload = {
        **metadata,
        "input_path": str(input_path),
        "rgba_path": str(output_path),
        "alpha_mask_path": str(alpha_path),
        "crop_box_xyxy": list(crop_box),
        "output_shape": list(cropped.shape),
        "config": asdict(config),
    }
    _write_json(metadata_path, payload)
    key = tuple(int(value) for value in metadata.get("key_color_bgr", [0, 0, 0]))
    return MaskingResult(output_path, alpha_path, metadata_path, coverage, crop_box, key)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--background-threshold", type=float, default=18.0)
    parser.add_argument("--soft-edge-width", type=float, default=34.0)
    return parser


def cli(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = prepare_object_asset(
        args.input,
        args.output,
        MaskingConfig(
            background_threshold=args.background_threshold,
            soft_edge_width=args.soft_edge_width,
        ),
    )
    print(f"RGBA object: {result.rgba_path}")
    print(f"Alpha mask: {result.alpha_mask_path}")
    print(f"Foreground coverage: {result.foreground_coverage:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
