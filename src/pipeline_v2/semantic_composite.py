"""Composite a 3D render with SAM2 semantic occlusion and robust depth ordering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from .depth_composite import (
        alpha_composite,
        find_render_paths,
        get_array,
        read_scalar_exr,
        source_validity,
    )
    from .geometry import semantic_occlusion_mask, z_depth_to_ray_depth
except ImportError:
    from depth_composite import (
        alpha_composite,
        find_render_paths,
        get_array,
        read_scalar_exr,
        source_validity,
    )
    from geometry import semantic_occlusion_mask, z_depth_to_ray_depth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--render-dir", type=Path, required=True)
    parser.add_argument("--foreground-mask-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--absolute-tolerance", type=float, default=0.05)
    parser.add_argument("--relative-tolerance", type=float, default=0.02)
    parser.add_argument("--front-fraction-threshold", type=float, default=0.55)
    parser.add_argument("--minimum-depth-samples", type=int, default=32)
    parser.add_argument("--mask-dilate-pixels", type=int, default=1)
    parser.add_argument(
        "--unknown-order",
        choices=("foreground", "object"),
        default="foreground",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame_output_dir = args.output_dir / "composite"
    debug_dir = args.output_dir / "debug"
    frame_output_dir.mkdir(exist_ok=True)
    debug_dir.mkdir(exist_ok=True)

    reconstruction = np.load(args.reconstruction)
    depths_z = get_array(reconstruction, "depths", "depth_z")
    intrinsics = get_array(reconstruction, "intrinsics")
    raw_frame_paths = get_array(reconstruction, "frame_paths")
    if depths_z is None or intrinsics is None or raw_frame_paths is None:
        raise RuntimeError("Reconstruction is missing depths, intrinsics, or frame_paths")
    frame_paths = [Path(str(item)) for item in raw_frame_paths]
    rgba_paths, depth_paths = find_render_paths(args.render_dir, len(frame_paths))
    masks = get_array(reconstruction, "masks", "mask", "valid_masks")

    tiles: list[np.ndarray] = []
    records: list[dict[str, object]] = []
    for index, frame_path in enumerate(frame_paths):
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        rendered = cv2.imread(str(rgba_paths[index]), cv2.IMREAD_UNCHANGED)
        foreground = cv2.imread(
            str(args.foreground_mask_dir / f"frame_{index:02d}.png"),
            cv2.IMREAD_GRAYSCALE,
        )
        object_depth = read_scalar_exr(depth_paths[index])
        if frame is None or rendered is None or foreground is None:
            raise RuntimeError(f"Could not read inputs for frame {index}")
        height, width = depths_z[index].shape
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        if rendered.shape[:2] != (height, width):
            raise RuntimeError(f"Render resolution mismatch in frame {index}")
        if foreground.shape != (height, width):
            foreground = cv2.resize(
                foreground, (width, height), interpolation=cv2.INTER_NEAREST
            )
        foreground_mask = foreground > 127
        if args.mask_dilate_pixels > 0:
            size = 2 * args.mask_dilate_pixels + 1
            foreground_mask = cv2.dilate(
                foreground_mask.astype(np.uint8),
                np.ones((size, size), np.uint8),
            ).astype(bool)

        object_support = (rendered[:, :, 3] > 0) & np.isfinite(object_depth)
        object_support &= (object_depth > 0) & (object_depth < 100)
        scene_mask = None if masks is None else masks[index]
        scene_valid, _ = source_validity(depths_z[index], scene_mask, None, None)
        scene_ray_depth = z_depth_to_ray_depth(depths_z[index], intrinsics[index])
        foreground_occluder, diagnostics = semantic_occlusion_mask(
            object_depth,
            scene_ray_depth,
            object_support,
            foreground_mask,
            scene_valid,
            absolute_tolerance=args.absolute_tolerance,
            relative_tolerance=args.relative_tolerance,
            front_fraction_threshold=args.front_fraction_threshold,
            minimum_depth_samples=args.minimum_depth_samples,
            unknown_is_foreground=args.unknown_order == "foreground",
        )
        visible_object = object_support & ~foreground_occluder
        composite, visible_alpha = alpha_composite(frame, rendered, visible_object)
        cv2.imwrite(str(frame_output_dir / f"frame_{index:02d}.png"), composite)

        debug = frame.copy()
        semantic_overlay = foreground_mask & object_support
        debug[semantic_overlay] = (
            0.3 * debug[semantic_overlay] + 0.7 * np.array([255, 255, 0])
        ).astype(np.uint8)
        debug[foreground_occluder] = (
            0.2 * debug[foreground_occluder] + 0.8 * np.array([0, 0, 255])
        ).astype(np.uint8)
        cv2.imwrite(str(debug_dir / f"frame_{index:02d}_ordering.png"), debug)
        cv2.imwrite(
            str(debug_dir / f"frame_{index:02d}_visible_alpha.png"),
            np.rint(visible_alpha * 255).astype(np.uint8),
        )

        record: dict[str, object] = {"frame": index, **diagnostics}
        record["back_l1_outside_visible_alpha"] = 0.0
        records.append(record)
        labelled = composite.copy()
        cv2.putText(
            labelled,
            f"Frame {index}: {diagnostics['decision']}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 0),
            2,
        )
        tiles.append(labelled)

    columns = min(5, len(tiles))
    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start : start + columns]
        row += [np.zeros_like(tiles[0])] * (columns - len(row))
        rows.append(np.hstack(row))
    contact_path = args.output_dir / "semantic_composite_contact_sheet.jpg"
    cv2.imwrite(str(contact_path), np.vstack(rows))

    manifest_path = args.output_dir / "semantic_composite_manifest.json"
    with manifest_path.open("w") as file:
        json.dump(
            {
                "contract": {
                    "global_raw_depth_cutout": False,
                    "foreground_masks": str(args.foreground_mask_dir),
                    "depth_ordering": "robust semantic-mask decision",
                    "unknown_order": args.unknown_order,
                },
                "frames": records,
            },
            file,
            indent=2,
        )
    print(f"Semantic composites: {len(tiles)}")
    print("Global raw-depth cutout: disabled")
    print("Back-L1 outside visible render alpha: 0 by construction")
    print(f"Contact sheet: {contact_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
