"""Expand sparse reconstructed cameras over every frame of a source video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from .timeline import (
        interpolate_camera_poses,
        interpolate_intrinsics,
        source_frame_index,
    )
except ImportError:
    from timeline import (
        interpolate_camera_poses,
        interpolate_intrinsics,
        source_frame_index,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--intrinsics-mode",
        choices=("median", "interpolate"),
        default="median",
        help="Use robust fixed calibration by default to prevent focal breathing.",
    )
    parser.add_argument(
        "--pose-interpolation",
        choices=("smooth", "linear"),
        default="smooth",
        help="Use continuous-velocity camera interpolation by default.",
    )
    return parser.parse_args()


def video_metadata(path: Path) -> tuple[int, float, int, int]:
    capture = cv2.VideoCapture(str(path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if frame_count <= 0 or fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Could not read complete video metadata from {path}")
    return frame_count, fps, width, height


def main() -> None:
    args = parse_args()
    reconstruction = np.load(args.reconstruction)
    required = {"intrinsics", "camera_poses", "frame_paths"}
    missing = required - set(reconstruction.files)
    if missing:
        raise RuntimeError(f"Reconstruction is missing {sorted(missing)}")
    depth_key = "depths" if "depths" in reconstruction.files else "depth_z"
    if depth_key not in reconstruction.files:
        raise RuntimeError("Reconstruction is missing depths/depth_z resolution metadata")

    key_indices = np.array(
        [
            source_frame_index(path, fallback)
            for fallback, path in enumerate(reconstruction["frame_paths"])
        ],
        dtype=np.int64,
    )
    frame_count, fps, target_width, target_height = video_metadata(args.video)
    if key_indices[0] != 0 or key_indices[-1] != frame_count - 1:
        raise RuntimeError(
            "Reconstruction must include the first and last source frames; "
            "full-timeline extrapolation is disabled"
        )
    depth_shape = np.asarray(reconstruction[depth_key]).squeeze().shape
    source_height, source_width = int(depth_shape[-2]), int(depth_shape[-1])

    poses = interpolate_camera_poses(
        reconstruction["camera_poses"],
        key_indices,
        frame_count,
        mode=args.pose_interpolation,
    )
    key_pose_error = float(
        np.max(np.abs(poses[key_indices] - reconstruction["camera_poses"]))
    )
    if key_pose_error > 1e-4:
        raise RuntimeError(
            f"Interpolated timeline does not reproduce key poses: {key_pose_error}"
        )
    intrinsics = interpolate_intrinsics(
        reconstruction["intrinsics"],
        key_indices,
        frame_count,
        (source_width, source_height),
        (target_width, target_height),
        mode=args.intrinsics_mode,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        camera_poses=poses.astype(np.float32),
        intrinsics=intrinsics.astype(np.float32),
        keyframe_indices=key_indices,
        source_indices=np.arange(frame_count, dtype=np.int64),
        resolution=np.array([target_width, target_height], dtype=np.int64),
        fps=np.array(fps, dtype=np.float32),
    )

    translations = poses[:, :3, 3]
    translation_steps = np.linalg.norm(np.diff(translations, axis=0), axis=1)
    translation_acceleration = np.linalg.norm(
        np.diff(translations, n=2, axis=0), axis=1
    )
    rotation_steps = []
    for first, second in zip(poses[:-1, :3, :3], poses[1:, :3, :3]):
        relative = first.T @ second
        angle = np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
        rotation_steps.append(float(np.degrees(angle)))
    manifest = {
        "source_reconstruction": str(args.reconstruction),
        "video": str(args.video),
        "frame_count": frame_count,
        "fps": fps,
        "resolution": [target_width, target_height],
        "reconstruction_resolution": [source_width, source_height],
        "keyframe_indices": key_indices.tolist(),
        "interpolation": {
            "translation": (
                "cubic_hermite_continuous_velocity"
                if args.pose_interpolation == "smooth"
                else "linear"
            ),
            "rotation": (
                "quaternion_squad_continuous_velocity"
                if args.pose_interpolation == "smooth"
                else "quaternion_slerp"
            ),
            "intrinsics": (
                "robust_median_after_resolution_scaling"
                if args.intrinsics_mode == "median"
                else "linear_after_resolution_scaling"
            ),
        },
        "diagnostics": {
            "max_translation_step": float(np.max(translation_steps)),
            "p95_translation_step": float(np.percentile(translation_steps, 95)),
            "max_translation_acceleration": float(
                np.max(translation_acceleration)
            ),
            "p95_translation_acceleration": float(
                np.percentile(translation_acceleration, 95)
            ),
            "max_rotation_step_degrees": float(np.max(rotation_steps)),
            "p95_rotation_step_degrees": float(np.percentile(rotation_steps, 95)),
            "maximum_key_pose_error": key_pose_error,
            "fx_range": [float(intrinsics[:, 0, 0].min()), float(intrinsics[:, 0, 0].max())],
            "fy_range": [float(intrinsics[:, 1, 1].min()), float(intrinsics[:, 1, 1].max())],
        },
    }
    manifest_path = args.output.with_suffix(".json")
    with manifest_path.open("w") as file:
        json.dump(manifest, file, indent=2)
    print(f"Full timeline frames: {frame_count}")
    print(f"Timeline: {args.output}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
