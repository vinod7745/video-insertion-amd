"""Depth-aware composition of Blender renders over MapAnything source frames."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

try:
    import cv2
except ModuleNotFoundError:  # Pure compositing helpers remain unit-testable without OpenCV.
    cv2 = None

try:
    from .geometry import depth_visibility_mask, z_depth_to_ray_depth
except ImportError:
    from geometry import depth_visibility_mask, z_depth_to_ray_depth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--render-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--absolute-tolerance", type=float, default=0.05)
    parser.add_argument("--relative-tolerance", type=float, default=0.02)
    parser.add_argument(
        "--show-object-on-unknown",
        action="store_true",
        help="Show the render where scene depth is invalid instead of preserving source pixels.",
    )
    parser.add_argument(
        "--confidence-percentile",
        type=float,
        default=None,
        help="Optionally reject scene depth below this per-frame confidence percentile.",
    )
    return parser.parse_args()


def get_array(archive: np.lib.npyio.NpzFile, *names: str) -> np.ndarray | None:
    for name in names:
        if name in archive.files:
            return archive[name]
    return None


def read_scalar_exr(path: Path) -> np.ndarray:
    if cv2 is None:
        raise RuntimeError("OpenCV is required to read Blender depth renders")
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise RuntimeError(
            f"Could not read {path}. Set OPENCV_IO_ENABLE_OPENEXR=1 before running."
        )
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    if depth.ndim != 2:
        raise RuntimeError(f"Expected scalar depth in {path}, got {depth.shape}")
    return depth.astype(np.float32)


def find_render_paths(render_dir: Path, frame_count: int) -> tuple[list[Path], list[Path]]:
    rgba_paths = sorted((render_dir / "rgba").glob("frame_*.png"))
    depth_paths = sorted((render_dir / "depth").glob("frame_*.exr"))
    if len(rgba_paths) != frame_count or len(depth_paths) != frame_count:
        raise RuntimeError(
            f"Expected {frame_count} RGBA/depth renders, found "
            f"{len(rgba_paths)} RGBA and {len(depth_paths)} depth files"
        )
    return rgba_paths, depth_paths


def source_validity(
    scene_depth_z: np.ndarray,
    mask: np.ndarray | None,
    confidence: np.ndarray | None,
    confidence_percentile: float | None,
) -> tuple[np.ndarray, float | None]:
    valid = np.isfinite(scene_depth_z) & (scene_depth_z > 0)
    if mask is not None:
        valid &= np.asarray(mask).squeeze().astype(bool)

    threshold = None
    if confidence is not None and confidence_percentile is not None:
        if not 0 <= confidence_percentile <= 100:
            raise ValueError("confidence-percentile must be between 0 and 100")
        confidence = np.asarray(confidence).squeeze()
        if not valid.any():
            return valid, threshold
        threshold = float(np.percentile(confidence[valid], confidence_percentile))
        valid &= confidence >= threshold
    return valid, threshold


def alpha_composite(
    frame: np.ndarray,
    rendered_bgra: np.ndarray,
    visible: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    source_alpha = rendered_bgra[:, :, 3].astype(np.float32) / 255.0
    visible_alpha = source_alpha * visible.astype(np.float32)
    alpha_3 = visible_alpha[:, :, None]
    rendered_bgr = rendered_bgra[:, :, :3].astype(np.float32)
    composite = np.rint(
        rendered_bgr * alpha_3 + frame.astype(np.float32) * (1.0 - alpha_3)
    )
    composite = np.clip(composite, 0, 255).astype(np.uint8)

    outside = visible_alpha == 0
    if not np.array_equal(composite[outside], frame[outside]):
        raise AssertionError("Back-L1 invariant failed outside visible render alpha")
    return composite, visible_alpha


def main() -> None:
    if cv2 is None:
        raise RuntimeError("OpenCV is required to run depth compositing")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    composite_dir = args.output_dir / "composite"
    debug_dir = args.output_dir / "debug"
    composite_dir.mkdir(exist_ok=True)
    debug_dir.mkdir(exist_ok=True)

    reconstruction = np.load(args.reconstruction)
    scene_depths_z = get_array(reconstruction, "depths", "depth_z")
    intrinsics = get_array(reconstruction, "intrinsics")
    frame_paths_raw = get_array(reconstruction, "frame_paths")
    if scene_depths_z is None or intrinsics is None or frame_paths_raw is None:
        raise RuntimeError(
            "Reconstruction must contain depths/depth_z, intrinsics, and frame_paths"
        )
    scene_depths_z = np.asarray(scene_depths_z).squeeze()
    frame_paths = [Path(str(item)) for item in frame_paths_raw]
    frame_count = len(frame_paths)
    if scene_depths_z.shape[0] != frame_count or len(intrinsics) != frame_count:
        raise RuntimeError("Reconstruction arrays have inconsistent frame counts")

    masks = get_array(reconstruction, "masks", "mask", "valid_masks")
    confidences = get_array(reconstruction, "confidences", "confidence", "conf")
    rgba_paths, object_depth_paths = find_render_paths(args.render_dir, frame_count)

    tiles: list[np.ndarray] = []
    records: list[dict[str, object]] = []
    for index in range(frame_count):
        frame = cv2.imread(str(frame_paths[index]), cv2.IMREAD_COLOR)
        rendered = cv2.imread(str(rgba_paths[index]), cv2.IMREAD_UNCHANGED)
        object_depth = read_scalar_exr(object_depth_paths[index])
        if frame is None or rendered is None or rendered.ndim != 3 or rendered.shape[2] != 4:
            raise RuntimeError(f"Could not read source/render pair {index}")

        height, width = scene_depths_z[index].shape
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        if rendered.shape[:2] != (height, width) or object_depth.shape != (height, width):
            raise RuntimeError(f"Resolution mismatch in frame {index}")

        object_support = (rendered[:, :, 3] > 0) & np.isfinite(object_depth)
        object_support &= (object_depth > 0) & (object_depth < 100)
        scene_mask = None if masks is None else masks[index]
        confidence = None if confidences is None else confidences[index]
        scene_valid, confidence_threshold = source_validity(
            scene_depths_z[index],
            scene_mask,
            confidence,
            args.confidence_percentile,
        )
        scene_ray_depth = z_depth_to_ray_depth(scene_depths_z[index], intrinsics[index])
        visible, occluder, unknown = depth_visibility_mask(
            object_depth,
            scene_ray_depth,
            object_support,
            scene_valid,
            absolute_tolerance=args.absolute_tolerance,
            relative_tolerance=args.relative_tolerance,
            show_object_on_unknown=args.show_object_on_unknown,
        )
        composite, visible_alpha = alpha_composite(frame, rendered, visible)

        composite_path = composite_dir / f"frame_{index:02d}.png"
        cv2.imwrite(str(composite_path), composite)
        cv2.imwrite(
            str(debug_dir / f"frame_{index:02d}_visible_alpha.png"),
            np.rint(visible_alpha * 255).astype(np.uint8),
        )
        debug = frame.copy()
        debug[occluder] = (
            0.25 * debug[occluder] + 0.75 * np.array([0, 0, 255])
        ).astype(np.uint8)
        debug[unknown] = (
            0.25 * debug[unknown] + 0.75 * np.array([0, 255, 255])
        ).astype(np.uint8)
        cv2.imwrite(str(debug_dir / f"frame_{index:02d}_visibility.png"), debug)

        support_pixels = int(object_support.sum())
        record = {
            "frame": index,
            "source": str(frame_paths[index]),
            "render_rgba": str(rgba_paths[index]),
            "render_depth": str(object_depth_paths[index]),
            "render_support_pixels": support_pixels,
            "visible_pixels": int(visible.sum()),
            "scene_occluder_pixels": int(occluder.sum()),
            "unknown_scene_pixels": int(unknown.sum()),
            "visible_fraction": float(visible.sum() / max(support_pixels, 1)),
            "scene_occluder_fraction": float(occluder.sum() / max(support_pixels, 1)),
            "unknown_scene_fraction": float(unknown.sum() / max(support_pixels, 1)),
            "confidence_threshold": confidence_threshold,
            "back_l1_outside_visible_alpha": 0.0,
        }
        records.append(record)

        labelled = composite.copy()
        cv2.putText(
            labelled,
            f"Frame {index}  occluded {record['scene_occluder_fraction']:.1%}",
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )
        tiles.append(labelled)

    columns = min(5, len(tiles))
    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start : start + columns]
        if len(row) < columns:
            row.extend([np.zeros_like(tiles[0])] * (columns - len(row)))
        rows.append(np.hstack(row))
    contact_sheet = np.vstack(rows)
    contact_path = args.output_dir / "depth_composite_contact_sheet.jpg"
    cv2.imwrite(str(contact_path), contact_sheet)

    manifest = {
        "depth_contract": {
            "scene": "MapAnything OpenCV camera-Z converted to camera ray distance",
            "object": "Blender Z render pass camera ray distance",
            "absolute_tolerance": args.absolute_tolerance,
            "relative_tolerance": args.relative_tolerance,
            "show_object_on_unknown": args.show_object_on_unknown,
            "confidence_percentile": args.confidence_percentile,
        },
        "debug_colors_bgr": {
            "scene_occluder": [0, 0, 255],
            "unknown_scene": [0, 255, 255],
        },
        "frames": records,
    }
    manifest_path = args.output_dir / "depth_composite_manifest.json"
    with manifest_path.open("w") as file:
        json.dump(manifest, file, indent=2)

    print(f"Depth-composited frames: {frame_count}")
    print("Back-L1 outside visible render alpha: 0 by construction")
    print(f"Contact sheet: {contact_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
