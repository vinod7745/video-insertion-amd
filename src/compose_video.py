"""Deterministic object-compositing baseline for the video-insertion project.

The core contract is intentionally simple:

* placement is explicit (static or keyframed), not guessed from a prompt;
* optional camera tracking only compensates for camera motion;
* the RGBA asset alpha channel is the generated-object mask;
* source pixels outside object + shadow masks are unchanged before encoding.

This is the dependable Stage 1/5 baseline. It does not pretend to implement the
later diffusion, DDIM-attention, or SAM2 stages described in the architecture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_ROOT = Path("/workspace/video-insertion")


@dataclass(frozen=True)
class Config:
    input_video: Path = DEFAULT_ROOT / "data/raw/input.mp4"
    asset: Path = DEFAULT_ROOT / "assets/car_topdown.png"
    output_video: Path = DEFAULT_ROOT / "outputs/demo_output.mp4"
    debug_video: Path | None = DEFAULT_ROOT / "outputs/demo_debug.mp4"
    trajectory_output: Path | None = DEFAULT_ROOT / "outputs/trajectory_resolved.json"
    report_output: Path | None = DEFAULT_ROOT / "outputs/run_report.json"
    mask_output_dir: Path | None = DEFAULT_ROOT / "outputs/masks"
    occluder_mask_dir: Path | None = None
    object_mask_dir: Path | None = None
    host_mask_dir: Path | None = None
    write_budget_keyframes_path: Path | None = None

    # static: object stays at one screen location (locked camera only).
    # keyframes: intentional object motion supplied in a JSON trajectory.
    # track_surface: compensate for camera motion using a static support region.
    mode: str = "track_surface"
    center_norm: tuple[float, float] = (0.82, 0.31)
    size_norm: tuple[float, float] = (0.105, 0.090)
    rotation_deg: float = 0.0
    keyframes_path: Path | None = None
    # center is appropriate for top-down sprites. bottom_center keeps an
    # upright object's contact edge on the bottom of the requested region.
    asset_anchor: str = "center"

    # Textured, static background region. Used only by track_surface.
    track_roi_norm: tuple[float, float, float, float] = (0.60, 0.08, 0.36, 0.36)
    fail_on_track_lost: bool = True
    max_hold_frames: int = 2

    max_frames: int | None = None
    codec: str = "mp4v"
    asset_gain: float = 0.88
    shadow_strength: float = 0.24
    shadow_blur_norm: float = 0.006
    shadow_offset_norm: tuple[float, float] = (0.006, 0.010)
    preserve_audio: bool = True


@dataclass(frozen=True)
class MediaInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    fourcc: str


@dataclass(frozen=True)
class Placement:
    frame_index: int
    center_x: float
    center_y: float
    width: float
    height: float
    rotation_deg: float = 0.0
    visible: bool = True
    confidence: float = 1.0
    source: str = "manual"
    track_status: str = "not_used"


@dataclass
class RunResult:
    output_video: Path
    debug_video: Path | None
    trajectory_output: Path | None
    report_output: Path | None
    frames_written: int
    warnings: list[str] = field(default_factory=list)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__} as JSON")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_video(path: Path) -> MediaInfo:
    if not path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open input video: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()

    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid source dimensions: {width}x{height}")
    if not math.isfinite(fps) or fps <= 0:
        raise RuntimeError(f"Invalid source FPS: {fps}")
    if frame_count <= 0:
        raise RuntimeError("Input reports no frames; normalize it to constant-frame-rate MP4 first")

    fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
    return MediaInfo(width, height, fps, frame_count, fourcc)


def load_asset(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"RGBA asset does not exist: {path}")

    asset = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if asset is None:
        raise RuntimeError(f"OpenCV could not decode asset: {path}")
    if asset.ndim != 3 or asset.shape[2] != 4:
        raise ValueError("Asset must be a PNG with a real alpha channel (BGRA/RGBA)")

    alpha = asset[:, :, 3]
    ys, xs = np.where(alpha > 2)
    if len(xs) == 0:
        raise ValueError("Asset alpha channel is completely transparent")
    if np.all(alpha == 255):
        raise ValueError("Asset alpha is fully opaque; remove its background before compositing")

    # Transparent margins were making the visible car much smaller than requested.
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return asset[y0:y1, x0:x1].copy()


def _initial_placement(config: Config, media: MediaInfo, frame_index: int = 0) -> Placement:
    cx, cy = config.center_norm
    nw, nh = config.size_norm
    values = (cx, cy, nw, nh, config.rotation_deg)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Placement values must be finite")
    if not (0 <= cx <= 1 and 0 <= cy <= 1):
        raise ValueError("center_norm must be inside [0, 1]")
    if not (0 < nw <= 1 and 0 < nh <= 1):
        raise ValueError("size_norm must be inside (0, 1]")

    return Placement(
        frame_index=frame_index,
        center_x=cx * media.width,
        center_y=cy * media.height,
        width=nw * media.width,
        height=nh * media.height,
        rotation_deg=config.rotation_deg,
        source=config.mode,
    )


def _effective_frame_count(config: Config, media: MediaInfo) -> int:
    if config.max_frames is None:
        return media.frame_count
    if config.max_frames <= 0:
        raise ValueError("max_frames must be positive")
    return min(config.max_frames, media.frame_count)


def build_static_trajectory(config: Config, media: MediaInfo) -> list[Placement]:
    initial = _initial_placement(config, media)
    return [
        Placement(**{**asdict(initial), "frame_index": i})
        for i in range(_effective_frame_count(config, media))
    ]


def _load_keyframe_payload(path: Path, media: MediaInfo) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Keyframe file does not exist: {path}")
    payload = json.loads(path.read_text())
    coordinate_space = payload.get("coordinate_space", "normalized")
    frames = payload.get("frames")
    if coordinate_space not in {"normalized", "source_pixels"}:
        raise ValueError("coordinate_space must be normalized or source_pixels")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Keyframe JSON must contain a non-empty frames list")

    normalized: list[dict[str, Any]] = []
    for item in frames:
        required = {"frame_index", "center_x", "center_y", "width", "height"}
        missing = required.difference(item)
        if missing:
            raise ValueError(f"Keyframe is missing fields: {sorted(missing)}")
        entry = dict(item)
        if coordinate_space == "normalized":
            entry["center_x"] = float(entry["center_x"]) * media.width
            entry["center_y"] = float(entry["center_y"]) * media.height
            entry["width"] = float(entry["width"]) * media.width
            entry["height"] = float(entry["height"]) * media.height
        normalized.append(entry)

    normalized.sort(key=lambda item: int(item["frame_index"]))
    if len({int(item["frame_index"]) for item in normalized}) != len(normalized):
        raise ValueError("Keyframe indices must be unique")
    return normalized


def build_keyframe_trajectory(config: Config, media: MediaInfo) -> list[Placement]:
    if config.keyframes_path is None:
        raise ValueError("mode=keyframes requires keyframes_path")
    keys = _load_keyframe_payload(config.keyframes_path, media)
    total = _effective_frame_count(config, media)
    result: list[Placement] = []

    for frame_index in range(total):
        left = max((k for k in keys if int(k["frame_index"]) <= frame_index), default=keys[0], key=lambda k: int(k["frame_index"]))
        right = min((k for k in keys if int(k["frame_index"]) >= frame_index), default=keys[-1], key=lambda k: int(k["frame_index"]))
        li, ri = int(left["frame_index"]), int(right["frame_index"])
        t = 0.0 if li == ri else (frame_index - li) / (ri - li)

        def lerp(
            name: str,
            default: float = 0.0,
            left_value: dict[str, Any] = left,
            right_value: dict[str, Any] = right,
            fraction: float = t,
        ) -> float:
            a = float(left_value.get(name, default))
            b = float(right_value.get(name, default))
            return (1.0 - fraction) * a + fraction * b

        nearest = left if abs(frame_index - li) <= abs(ri - frame_index) else right
        result.append(
            Placement(
                frame_index=frame_index,
                center_x=lerp("center_x"),
                center_y=lerp("center_y"),
                width=lerp("width"),
                height=lerp("height"),
                rotation_deg=lerp("rotation_deg"),
                visible=bool(nearest.get("visible", True)),
                confidence=1.0,
                source="keyframes",
            )
        )
    return result


def _roi_mask(media: MediaInfo, roi_norm: Sequence[float], placement: Placement) -> np.ndarray:
    x, y, w, h = roi_norm
    if len(roi_norm) != 4 or not all(math.isfinite(float(v)) for v in roi_norm):
        raise ValueError("track_roi_norm must contain four finite values")
    x0 = int(np.clip(x * media.width, 0, media.width - 1))
    y0 = int(np.clip(y * media.height, 0, media.height - 1))
    x1 = int(np.clip((x + w) * media.width, x0 + 1, media.width))
    y1 = int(np.clip((y + h) * media.height, y0 + 1, media.height))
    mask = np.zeros((media.height, media.width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255

    # Do not track pixels where the future object will be inserted.
    margin = 8
    px0 = max(0, int(placement.center_x - placement.width / 2) - margin)
    py0 = max(0, int(placement.center_y - placement.height / 2) - margin)
    px1 = min(media.width, int(placement.center_x + placement.width / 2) + margin)
    py1 = min(media.height, int(placement.center_y + placement.height / 2) + margin)
    mask[py0:py1, px0:px1] = 0
    return mask


def _detect_reference_points(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=120,
        qualityLevel=0.01,
        minDistance=7,
        mask=mask,
        blockSize=7,
        useHarrisDetector=False,
    )
    if points is None or len(points) < 12:
        count = 0 if points is None else len(points)
        raise RuntimeError(f"Tracking ROI has only {count} usable corners; choose a more textured static region")
    return points.astype(np.float32)


def _placement_corners(placement: Placement) -> np.ndarray:
    angle = math.radians(placement.rotation_deg)
    axis_x = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
    axis_y = np.array([-math.sin(angle), math.cos(angle)], dtype=np.float32)
    center = np.array([placement.center_x, placement.center_y], dtype=np.float32)
    half_x = axis_x * (placement.width / 2.0)
    half_y = axis_y * (placement.height / 2.0)
    return np.array(
        [
            center - half_x - half_y,
            center + half_x - half_y,
            center + half_x + half_y,
            center - half_x + half_y,
        ],
        dtype=np.float32,
    )


def _placement_from_homography(
    initial: Placement,
    homography: np.ndarray,
    frame_index: int,
    status: str,
    confidence: float,
) -> Placement:
    original = _placement_corners(initial).reshape(1, -1, 2)
    corners = cv2.perspectiveTransform(original, homography).reshape(-1, 2)
    center = corners.mean(axis=0)
    width = (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3])) / 2.0
    height = (np.linalg.norm(corners[2] - corners[1]) + np.linalg.norm(corners[3] - corners[0])) / 2.0
    direction = corners[1] - corners[0]
    rotation = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    return Placement(
        frame_index=frame_index,
        center_x=float(center[0]),
        center_y=float(center[1]),
        width=float(width),
        height=float(height),
        rotation_deg=rotation,
        visible=status != "lost",
        confidence=confidence,
        source="track_surface",
        track_status=status,
    )


def _reprojection_error(reference: np.ndarray, current: np.ndarray, homography: np.ndarray) -> np.ndarray:
    projected = cv2.perspectiveTransform(reference.reshape(1, -1, 2), homography).reshape(-1, 2)
    return np.linalg.norm(projected - current.reshape(-1, 2), axis=1)


def _replenish_tracks(
    gray: np.ndarray,
    reference_points: np.ndarray,
    current_points: np.ndarray,
    reference_mask: np.ndarray,
    homography: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(current_points) >= 60:
        return reference_points, current_points

    height, width = gray.shape
    current_mask = cv2.warpPerspective(reference_mask, homography, (width, height), flags=cv2.INTER_NEAREST)
    for point in current_points.reshape(-1, 2):
        cv2.circle(current_mask, tuple(np.rint(point).astype(int)), 8, 0, -1)
    new_current = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=120 - len(current_points),
        qualityLevel=0.01,
        minDistance=7,
        mask=current_mask,
        blockSize=7,
    )
    if new_current is None:
        return reference_points, current_points

    inverse = np.linalg.inv(homography)
    new_reference = cv2.perspectiveTransform(new_current.reshape(1, -1, 2), inverse).reshape(-1, 1, 2)
    return (
        np.concatenate([reference_points, new_reference.astype(np.float32)], axis=0),
        np.concatenate([current_points, new_current.astype(np.float32)], axis=0),
    )


def build_tracked_trajectory(config: Config, media: MediaInfo) -> tuple[list[Placement], list[dict[str, Any]]]:
    total = _effective_frame_count(config, media)
    initial = _initial_placement(config, media)
    cap = cv2.VideoCapture(str(config.input_video))
    ok, first = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Could not decode frame 0 for tracking")

    reference_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    mask = _roi_mask(media, config.track_roi_norm, initial)
    reference_points = _detect_reference_points(reference_gray, mask)
    current_points = reference_points.copy()
    previous_gray = reference_gray
    last_matrix = np.eye(3, dtype=np.float64)
    hold_count = 0

    placements = [Placement(**{**asdict(initial), "source": "track_surface", "track_status": "reference"})]
    diagnostics: list[dict[str, Any]] = [
        {"frame_index": 0, "status": "reference", "tracks": len(reference_points), "inliers": len(reference_points), "median_error": 0.0}
    ]

    lk = {
        "winSize": (31, 31),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    }
    frame_diagonal = math.hypot(media.width, media.height)
    max_step_translation = max(4.0, frame_diagonal * 0.35 / media.fps)
    max_step_rotation = max(2.0, 60.0 / media.fps)
    max_step_scale = max(0.025, 1.20 / media.fps)

    for frame_index in range(1, total):
        ok, current = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"Video ended unexpectedly at frame {frame_index}")
        current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)

        forward, status_f, _ = cv2.calcOpticalFlowPyrLK(previous_gray, current_gray, current_points, None, **lk)
        if forward is None or status_f is None:
            backward = None
            status_b = None
        else:
            backward, status_b, _ = cv2.calcOpticalFlowPyrLK(current_gray, previous_gray, forward, None, **lk)

        if forward is None or backward is None or status_b is None:
            valid = np.zeros(len(current_points), dtype=bool)
            fb_error = np.full(len(current_points), np.inf)
        else:
            fb_error = np.linalg.norm(current_points.reshape(-1, 2) - backward.reshape(-1, 2), axis=1)
            valid = (status_f.ravel() == 1) & (status_b.ravel() == 1) & (fb_error <= 1.0)

        ref_good = reference_points.reshape(-1, 2)[valid]
        cur_good = forward.reshape(-1, 2)[valid] if forward is not None else np.empty((0, 2), np.float32)
        matrix: np.ndarray | None = None
        inlier_mask: np.ndarray | None = None
        if len(ref_good) >= 12:
            matrix, inlier_mask = cv2.findHomography(
                ref_good,
                cur_good,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.0,
                maxIters=3000,
                confidence=0.995,
            )

        inliers = 0 if inlier_mask is None else int(inlier_mask.sum())
        inlier_ratio = 0.0 if len(ref_good) == 0 else inliers / len(ref_good)
        if matrix is not None and inlier_mask is not None and inliers:
            reprojection = _reprojection_error(ref_good, cur_good, matrix)
            median_error = float(np.median(reprojection[inlier_mask.ravel().astype(bool)]))
        else:
            median_error = math.inf
        status = "ok"
        reason = ""

        if matrix is None:
            status, reason = "held", "affine_estimation_failed"
        else:
            candidate = _placement_from_homography(initial, matrix, frame_index, "ok", inlier_ratio)
            previous = _placement_from_homography(initial, last_matrix, frame_index - 1, "ok", 1.0)
            step_translation = math.dist(
                (candidate.center_x, candidate.center_y),
                (previous.center_x, previous.center_y),
            )
            valid_transform = (
                inliers >= 12
                and inlier_ratio >= 0.35
                and median_error <= 1.5
                and 1.0 - max_step_scale
                <= candidate.width / max(previous.width, 1e-8)
                <= 1.0 + max_step_scale
                and 1.0 - max_step_scale
                <= candidate.height / max(previous.height, 1e-8)
                <= 1.0 + max_step_scale
                and abs(candidate.rotation_deg - previous.rotation_deg) <= max_step_rotation
                and step_translation <= max_step_translation
            )
            if valid_transform:
                last_matrix = matrix.astype(np.float64)
                hold_count = 0
            else:
                status, reason = "held", "validation_failed"

        if status == "held":
            hold_count += 1
            if hold_count > config.max_hold_frames:
                status = "lost"
                if config.fail_on_track_lost:
                    cap.release()
                    raise RuntimeError(
                        f"Surface tracking lost at frame {frame_index}: {reason}. "
                        "Use mode=static for a static camera or provide keyframes."
                    )

        confidence = min(1.0, inlier_ratio) if status == "ok" else 0.0
        placements.append(_placement_from_homography(initial, last_matrix, frame_index, status, confidence))
        diagnostics.append(
            {
                "frame_index": frame_index,
                "status": status,
                "reason": reason,
                "tracks": len(ref_good),
                "inliers": inliers,
                "inlier_ratio": inlier_ratio,
                "median_reprojection_error": median_error,
                "matrix": last_matrix.tolist(),
            }
        )

        # Keep only RANSAC inliers, then add new points by mapping them back to
        # frame-0 coordinates through the inverse absolute homography.
        tracks_updated = False
        if inlier_mask is not None and inliers >= 12:
            keep = inlier_mask.ravel().astype(bool)
            reference_points = ref_good[keep].reshape(-1, 1, 2).astype(np.float32)
            current_points = cur_good[keep].reshape(-1, 1, 2).astype(np.float32)
            reference_points, current_points = _replenish_tracks(
                current_gray,
                reference_points,
                current_points,
                mask,
                last_matrix,
            )
            tracks_updated = True
        elif forward is not None and np.count_nonzero(valid) >= 12:
            reference_points = ref_good.reshape(-1, 1, 2).astype(np.float32)
            current_points = cur_good.reshape(-1, 1, 2).astype(np.float32)
            tracks_updated = True
        if not tracks_updated:
            # previous_gray advances below, so current_points must also be in
            # the current frame. Project the retained frame-0 coordinates with
            # the last accepted homography instead of carrying stale points.
            current_points = cv2.perspectiveTransform(
                reference_points.reshape(1, -1, 2), last_matrix
            ).reshape(-1, 1, 2).astype(np.float32)
            reference_points, current_points = _replenish_tracks(
                current_gray,
                reference_points,
                current_points,
                mask,
                last_matrix,
            )
        previous_gray = current_gray

    cap.release()
    return placements, diagnostics


def _mask_pose(mask: np.ndarray) -> tuple[float, float, float, float, float] | None:
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return None
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[label, cv2.CC_STAT_AREA])
    if area < 20:
        return None
    width = float(stats[label, cv2.CC_STAT_WIDTH])
    height = float(stats[label, cv2.CC_STAT_HEIGHT])
    center_x, center_y = (float(value) for value in centroids[label])
    return center_x, center_y, width, height, area


def build_host_relative_trajectory(
    config: Config,
    media: MediaInfo,
) -> tuple[list[Placement], list[dict[str, Any]]]:
    """Follow a segmented host while preserving the user's frame-0 offset.

    This is the explicit contract for instructions such as "move the car beside
    the train." The host masks decide motion and scale; the object prompt does
    not. Use the same masks as occluders only when the host is in front.
    """
    if config.host_mask_dir is None:
        raise ValueError("mode=host_relative requires host_mask_dir")
    total = _effective_frame_count(config, media)
    initial_object = _initial_placement(config, media)
    first_mask = _read_frame_mask(config.host_mask_dir, 0, media, "host")
    assert first_mask is not None
    first_pose = _mask_pose(first_mask)
    if first_pose is None:
        raise ValueError("Frame 0 host mask is empty or degenerate")
    host_x0, host_y0, _, _, host_area0 = first_pose
    offset_x = initial_object.center_x - host_x0
    offset_y = initial_object.center_y - host_y0

    placements: list[Placement] = []
    diagnostics: list[dict[str, Any]] = []
    previous_pose = first_pose
    for frame_index in range(total):
        mask = _read_frame_mask(config.host_mask_dir, frame_index, media, "host")
        assert mask is not None
        pose = _mask_pose(mask)
        status = "ok"
        if pose is None:
            pose = previous_pose
            status = "held"
        else:
            previous_pose = pose
        host_x, host_y, host_w, host_h, host_area = pose
        scale = math.sqrt(max(host_area, 1.0) / max(host_area0, 1.0))
        scale = float(np.clip(scale, 0.25, 4.0))
        confidence = 1.0 if status == "ok" else 0.0
        placements.append(
            Placement(
                frame_index=frame_index,
                center_x=host_x + offset_x * scale,
                center_y=host_y + offset_y * scale,
                width=initial_object.width * scale,
                height=initial_object.height * scale,
                rotation_deg=initial_object.rotation_deg,
                visible=True,
                confidence=confidence,
                source="host_relative",
                track_status=status,
            )
        )
        diagnostics.append(
            {
                "frame_index": frame_index,
                "status": status,
                "host_center": [host_x, host_y],
                "host_size": [host_w, host_h],
                "host_area": host_area,
                "scale": scale,
                "offset_from_host_frame0": [offset_x, offset_y],
            }
        )
    return placements, diagnostics


def build_trajectory(config: Config, media: MediaInfo) -> tuple[list[Placement], list[dict[str, Any]]]:
    if config.mode == "static":
        return build_static_trajectory(config, media), []
    if config.mode == "keyframes":
        return build_keyframe_trajectory(config, media), []
    if config.mode == "track_surface":
        return build_tracked_trajectory(config, media)
    if config.mode == "host_relative":
        return build_host_relative_trajectory(config, media)
    raise ValueError("mode must be one of: static, keyframes, track_surface, host_relative")


def _rotate_bgra(image: np.ndarray, angle_deg: float) -> np.ndarray:
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    bound_w = max(1, math.ceil(height * sine + width * cosine))
    bound_h = max(1, math.ceil(height * cosine + width * sine))
    matrix[0, 2] += bound_w / 2.0 - center[0]
    matrix[1, 2] += bound_h / 2.0 - center[1]
    return cv2.warpAffine(
        image,
        matrix,
        (bound_w, bound_h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _place_layer(layer: np.ndarray, canvas_shape: tuple[int, int], center_x: float, center_y: float) -> tuple[np.ndarray, float]:
    canvas_h, canvas_w = canvas_shape
    layer_h, layer_w = layer.shape[:2]
    left = round(center_x - layer_w / 2)
    top = round(center_y - layer_h / 2)
    right = left + layer_w
    bottom = top + layer_h

    clip_left = max(0, left)
    clip_top = max(0, top)
    clip_right = min(canvas_w, right)
    clip_bottom = min(canvas_h, bottom)
    if clip_left >= clip_right or clip_top >= clip_bottom:
        return np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8), 1.0

    source_left = clip_left - left
    source_top = clip_top - top
    source_right = source_left + (clip_right - clip_left)
    source_bottom = source_top + (clip_bottom - clip_top)
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    canvas[clip_top:clip_bottom, clip_left:clip_right] = layer[source_top:source_bottom, source_left:source_right]
    retained = (clip_right - clip_left) * (clip_bottom - clip_top)
    clipped_fraction = 1.0 - retained / max(1, layer_w * layer_h)
    return canvas, float(clipped_fraction)


def _boundary_gradient_gap(frame_bgr: np.ndarray, object_mask: np.ndarray) -> float | None:
    binary = (object_mask > 0).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    inner = binary - cv2.erode(binary, kernel)
    outer = cv2.dilate(binary, kernel) - binary
    if np.count_nonzero(inner) == 0 or np.count_nonzero(outer) == 0:
        return None
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.linalg.norm(lab[inner > 0].mean(axis=0) - lab[outer > 0].mean(axis=0)))


def composite_frame(
    frame_bgr: np.ndarray,
    asset_bgra: np.ndarray,
    placement: Placement,
    config: Config,
    occluder_mask: np.ndarray | None = None,
    object_mask_override: np.ndarray | None = None,
    write_budget: Placement | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    if not placement.visible:
        empty = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        masks = {
            "placement": empty,
            "object": empty.copy(),
            "boundary_ring": empty.copy(),
            "evaluation_background": np.full_like(empty, 255),
        }
        return frame_bgr.copy(), masks, {"back_l1": 0.0, "clipped_fraction": 0.0}
    if placement.width <= 1 or placement.height <= 1:
        raise ValueError(f"Frame {placement.frame_index}: placement size is too small")

    if config.asset_anchor not in {"center", "bottom_center"}:
        raise ValueError("asset_anchor must be center or bottom_center")

    asset_h, asset_w = asset_bgra.shape[:2]
    scale = min(placement.width / asset_w, placement.height / asset_h)
    resized_w = max(1, round(asset_w * scale))
    resized_h = max(1, round(asset_h * scale))
    resized = cv2.resize(asset_bgra, (resized_w, resized_h), interpolation=cv2.INTER_LANCZOS4)
    resized[:, :, :3] = np.clip(resized[:, :, :3].astype(np.float32) * config.asset_gain, 0, 255).astype(np.uint8)
    rotated = _rotate_bgra(resized, placement.rotation_deg)
    layer_center_x = placement.center_x
    layer_center_y = placement.center_y
    if config.asset_anchor == "bottom_center":
        target_bottom = placement.center_y + placement.height / 2.0
        layer_center_y = target_bottom - rotated.shape[0] / 2.0
    layer, clipped_fraction = _place_layer(
        rotated,
        frame_bgr.shape[:2],
        layer_center_x,
        layer_center_y,
    )

    budget = write_budget or placement
    placement_mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
    placement_corners = cv2.boxPoints(
        ((budget.center_x, budget.center_y), (budget.width, budget.height), budget.rotation_deg)
    ).astype(np.int32)
    cv2.fillConvexPoly(placement_mask, placement_corners, 255)
    placement_active = placement_mask > 0
    background_fraction = 1.0 - float(np.count_nonzero(placement_active) / placement_active.size)
    if background_fraction < 0.05:
        raise ValueError(
            f"Frame {placement.frame_index}: placement leaves only {background_fraction:.1%} "
            "evaluable background; reduce the placement region"
        )

    alpha = layer[:, :, 3].astype(np.float32) / 255.0
    if object_mask_override is not None:
        if object_mask_override.shape != frame_bgr.shape[:2]:
            raise ValueError(
                f"Frame {placement.frame_index}: propagated object mask shape "
                f"{object_mask_override.shape} does not match video shape {frame_bgr.shape[:2]}"
            )
        alpha *= object_mask_override.astype(np.float32) / 255.0
    if occluder_mask is not None:
        if occluder_mask.shape != frame_bgr.shape[:2]:
            raise ValueError(
                f"Frame {placement.frame_index}: occluder mask shape {occluder_mask.shape} "
                f"does not match video shape {frame_bgr.shape[:2]}"
        )
        alpha *= 1.0 - (occluder_mask.astype(np.float32) / 255.0)
    alpha *= placement_active.astype(np.float32)
    object_mask = alpha > (1.0 / 255.0)

    blur_sigma = max(0.5, config.shadow_blur_norm * min(frame_bgr.shape[:2]))
    shadow = cv2.GaussianBlur(alpha, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    offset_x = round(config.shadow_offset_norm[0] * frame_bgr.shape[1])
    offset_y = round(config.shadow_offset_norm[1] * frame_bgr.shape[0])
    shadow_matrix = np.array([[1.0, 0.0, offset_x], [0.0, 1.0, offset_y]], dtype=np.float32)
    shadow = cv2.warpAffine(shadow, shadow_matrix, (frame_bgr.shape[1], frame_bgr.shape[0]), borderValue=0)
    shadow = np.clip(shadow * config.shadow_strength, 0.0, 1.0)
    shadow *= placement_active.astype(np.float32)
    if occluder_mask is not None:
        shadow *= 1.0 - (occluder_mask.astype(np.float32) / 255.0)

    source = frame_bgr.astype(np.float32)
    shadowed = source * (1.0 - shadow[:, :, None])
    foreground = layer[:, :, :3].astype(np.float32)
    output = foreground * alpha[:, :, None] + shadowed * (1.0 - alpha[:, :, None])
    output = np.clip(np.rint(output), 0, 255).astype(np.uint8)

    # Enforce the background-preservation invariant before lossy video encoding.
    # The placement mask is the complete write budget. Nothing outside it may
    # change, including feathering and shadow pixels.
    output[~placement_active] = frame_bgr[~placement_active]
    if np.any(~placement_active):
        back_l1 = float(
            np.abs(
                output[~placement_active].astype(np.int16)
                - frame_bgr[~placement_active].astype(np.int16)
            ).mean()
        )
    else:
        back_l1 = 0.0
    if back_l1 != 0.0:
        raise AssertionError(f"Frame {placement.frame_index}: Back-L1 invariant failed ({back_l1})")

    object_u8 = object_mask.astype(np.uint8) * 255
    kernel = np.ones((5, 5), dtype=np.uint8)
    boundary_ring = cv2.subtract(cv2.dilate(object_u8, kernel, iterations=1), object_u8)
    boundary_ring = cv2.bitwise_and(boundary_ring, placement_mask)
    evaluation_background = cv2.bitwise_not(placement_mask)
    masks = {
        "placement": placement_mask,
        "object": object_u8,
        "boundary_ring": boundary_ring,
        "evaluation_background": evaluation_background,
    }
    boundary_gap = _boundary_gradient_gap(output, object_u8)

    return output, masks, {
        "back_l1": back_l1,
        "clipped_fraction": clipped_fraction,
        "object_pixels": float(np.count_nonzero(object_mask)),
        "placement_pixels": float(np.count_nonzero(placement_active)),
        "boundary_gradient_gap": boundary_gap,
    }


def _draw_debug(frame: np.ndarray, placement: Placement, metrics: dict[str, float]) -> np.ndarray:
    debug = frame.copy()
    rect = ((placement.center_x, placement.center_y), (placement.width, placement.height), placement.rotation_deg)
    corners = cv2.boxPoints(rect).astype(np.int32)
    color = (60, 210, 60) if placement.confidence >= 0.6 else (30, 170, 255)
    cv2.polylines(debug, [corners], True, color, 2, cv2.LINE_AA)
    center = (round(placement.center_x), round(placement.center_y))
    cv2.drawMarker(debug, center, color, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
    label = (
        f"f={placement.frame_index} mode={placement.source} "
        f"track={placement.track_status} conf={placement.confidence:.2f} "
        f"clip={metrics.get('clipped_fraction', 0.0):.2f}"
    )
    cv2.putText(debug, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(debug, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return debug


def _read_frame_mask(
    directory: Path | None,
    frame_index: int,
    media: MediaInfo,
    label: str,
) -> np.ndarray | None:
    if directory is None:
        return None
    path = directory / f"{frame_index:05d}.png"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} mask for frame {frame_index}: {path}")
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Could not decode {label} mask: {path}")
    if mask.shape != (media.height, media.width):
        raise ValueError(
            f"{label.title()} mask {path} is {mask.shape[1]}x{mask.shape[0]}; "
            f"expected {media.width}x{media.height}"
        )
    return mask


def _read_occluder_mask(directory: Path | None, frame_index: int, media: MediaInfo) -> np.ndarray | None:
    return _read_frame_mask(directory, frame_index, media, "occluder")


def _open_writer(path: Path, media: MediaInfo, codec: str) -> cv2.VideoWriter:
    if len(codec) != 4:
        raise ValueError("codec must be a four-character OpenCV FourCC such as mp4v")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), media.fps, (media.width, media.height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not open video writer for {path} with codec {codec}")
    return writer


def _remux_audio(silent_video: Path, source_video: Path, output_video: Path, warnings: list[str]) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        shutil.move(str(silent_video), str(output_video))
        warnings.append("ffmpeg was not found; output is silent")
        return

    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(silent_video),
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(output_video),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        shutil.move(str(silent_video), str(output_video))
        warnings.append(f"Audio remux failed; output is silent: {completed.stderr.strip()}")
    else:
        silent_video.unlink(missing_ok=True)


def _serialize_trajectory(media: MediaInfo, placements: Iterable[Placement]) -> dict[str, Any]:
    return {
        "version": 1,
        "coordinate_space": "source_pixels",
        "frame_size": [media.width, media.height],
        "mask_convention": "1 = selected/active",
        "frames": [asdict(item) for item in placements],
    }


def preview_first_frame(config: Config, output_path: Path | None = None) -> Path:
    media = probe_video(config.input_video)
    asset = load_asset(config.asset)
    placement = _initial_placement(config, media)
    cap = cv2.VideoCapture(str(config.input_video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not decode frame 0")
    occluder = _read_occluder_mask(config.occluder_mask_dir, 0, media)
    object_mask = _read_frame_mask(config.object_mask_dir, 0, media, "object")
    composed, _, metrics = composite_frame(frame, asset, placement, config, occluder, object_mask)
    preview = _draw_debug(composed, placement, metrics)
    path = output_path or config.output_video.with_name("placement_preview.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), preview):
        raise RuntimeError(f"Could not write preview image: {path}")
    return path


def run(config: Config) -> RunResult:
    started = time.time()
    media = probe_video(config.input_video)
    asset = load_asset(config.asset)
    placements, tracking_diagnostics = build_trajectory(config, media)
    if config.write_budget_keyframes_path is not None:
        budget_config = replace(
            config,
            mode="keyframes",
            keyframes_path=config.write_budget_keyframes_path,
            write_budget_keyframes_path=None,
        )
        budget_placements, _ = build_trajectory(budget_config, media)
    else:
        budget_placements = placements
    if len(budget_placements) != len(placements):
        raise ValueError("Render trajectory and write-budget trajectory have different lengths")
    expected_frames = len(placements)
    warnings: list[str] = []

    if config.trajectory_output is not None:
        _write_json(config.trajectory_output, _serialize_trajectory(media, placements))
    if config.mask_output_dir is not None:
        for name in ("placement", "object", "boundary_ring", "evaluation_background"):
            (config.mask_output_dir / name).mkdir(parents=True, exist_ok=True)

    config.output_video.parent.mkdir(parents=True, exist_ok=True)
    silent_output = config.output_video.with_name(config.output_video.stem + ".silent" + config.output_video.suffix)
    render_target = silent_output if config.preserve_audio else config.output_video
    render_target.unlink(missing_ok=True)
    writer = _open_writer(render_target, media, config.codec)
    debug_writer = _open_writer(config.debug_video, media, config.codec) if config.debug_video else None

    cap = cv2.VideoCapture(str(config.input_video))
    if not cap.isOpened():
        writer.release()
        if debug_writer:
            debug_writer.release()
        raise RuntimeError("Input video could not be reopened for rendering")

    frame_metrics: list[dict[str, Any]] = []
    frames_written = 0
    try:
        for placement, write_budget in zip(placements, budget_placements, strict=True):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Decode stopped at frame {placement.frame_index}; expected {expected_frames}")
            if frame.shape[:2] != (media.height, media.width):
                raise RuntimeError(f"Frame {placement.frame_index} changed dimensions unexpectedly")

            occluder = _read_occluder_mask(config.occluder_mask_dir, placement.frame_index, media)
            object_mask = _read_frame_mask(
                config.object_mask_dir, placement.frame_index, media, "object"
            )
            output, masks, metrics = composite_frame(
                frame,
                asset,
                placement,
                config,
                occluder,
                object_mask,
                write_budget,
            )
            if metrics["clipped_fraction"] > 0.15:
                warnings.append(f"Frame {placement.frame_index}: {metrics['clipped_fraction']:.1%} of the asset bounds were clipped")
            writer.write(output)
            if debug_writer is not None:
                debug_writer.write(_draw_debug(output, placement, metrics))
            if config.mask_output_dir is not None:
                filename = f"{placement.frame_index:05d}.png"
                for name, mask in masks.items():
                    destination = config.mask_output_dir / name / filename
                    if not cv2.imwrite(str(destination), mask):
                        raise RuntimeError(f"Could not write mask: {destination}")
            frame_metrics.append({"frame_index": placement.frame_index, **metrics})
            frames_written += 1
    finally:
        cap.release()
        writer.release()
        if debug_writer is not None:
            debug_writer.release()

    if frames_written != expected_frames:
        raise AssertionError(f"Wrote {frames_written} frames; expected {expected_frames}")
    if not render_target.is_file() or render_target.stat().st_size == 0:
        raise RuntimeError(f"Encoder produced no output: {render_target}")

    if config.preserve_audio:
        config.output_video.unlink(missing_ok=True)
        _remux_audio(render_target, config.input_video, config.output_video, warnings)

    output_info = probe_video(config.output_video)
    if (output_info.width, output_info.height) != (media.width, media.height):
        raise AssertionError("Output resolution does not match source resolution")
    if abs(output_info.fps - media.fps) > 0.02:
        raise AssertionError("Output FPS does not match source FPS")
    if output_info.frame_count != frames_written:
        warnings.append(f"Output reports {output_info.frame_count} frames; renderer wrote {frames_written}")

    boundary_values = [
        float(item["boundary_gradient_gap"])
        for item in frame_metrics
        if item.get("boundary_gradient_gap") is not None
    ]
    report = {
        "contract": "four_mask_hard_composite_v2",
        "config": asdict(config),
        "input": {**asdict(media), "sha256": _sha256(config.input_video)},
        "asset": {"path": config.asset, "sha256": _sha256(config.asset), "cropped_shape": list(asset.shape)},
        "output": {**asdict(output_info), "path": config.output_video, "sha256": _sha256(config.output_video)},
        "frames_written": frames_written,
        "max_back_l1_before_encoding": max((item["back_l1"] for item in frame_metrics), default=0.0),
        "mean_boundary_gradient_gap_before_encoding": (
            float(np.mean(boundary_values)) if boundary_values else None
        ),
        "tracking": tracking_diagnostics,
        "mask_output_dir": config.mask_output_dir,
        "occluder_mask_dir": config.occluder_mask_dir,
        "object_mask_dir": config.object_mask_dir,
        "host_mask_dir": config.host_mask_dir,
        "warnings": sorted(set(warnings)),
        "elapsed_seconds": time.time() - started,
        "versions": {"python": sys.version.split()[0], "opencv": cv2.__version__, "numpy": np.__version__},
    }
    if config.report_output is not None:
        _write_json(config.report_output, report)

    return RunResult(
        output_video=config.output_video,
        debug_video=config.debug_video,
        trajectory_output=config.trajectory_output,
        report_output=config.report_output,
        frames_written=frames_written,
        warnings=sorted(set(warnings)),
    )


def _pair(values: Sequence[float]) -> tuple[float, float]:
    return float(values[0]), float(values[1])


def _quad(values: Sequence[float]) -> tuple[float, float, float, float]:
    return tuple(float(value) for value in values)  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Config.input_video)
    parser.add_argument("--asset", type=Path, default=Config.asset)
    parser.add_argument("--output", type=Path, default=Config.output_video)
    parser.add_argument("--debug-output", type=Path, default=Config.debug_video)
    parser.add_argument("--trajectory-output", type=Path, default=Config.trajectory_output)
    parser.add_argument("--report-output", type=Path, default=Config.report_output)
    parser.add_argument("--mask-output-dir", type=Path, default=Config.mask_output_dir)
    parser.add_argument("--occluder-mask-dir", type=Path)
    parser.add_argument("--object-mask-dir", type=Path)
    parser.add_argument(
        "--mode",
        choices=("static", "keyframes", "track_surface", "host_relative"),
        default="static",
    )
    parser.add_argument("--center", nargs=2, type=float, metavar=("X", "Y"), default=Config.center_norm)
    parser.add_argument("--size", nargs=2, type=float, metavar=("W", "H"), default=Config.size_norm)
    parser.add_argument("--rotation", type=float, default=0.0)
    parser.add_argument("--keyframes", type=Path)
    parser.add_argument("--write-budget-keyframes", type=Path)
    parser.add_argument(
        "--asset-anchor",
        choices=("center", "bottom_center"),
        default=Config.asset_anchor,
    )
    parser.add_argument("--host-mask-dir", type=Path)
    parser.add_argument("--track-roi", nargs=4, type=float, metavar=("X", "Y", "W", "H"), default=Config.track_roi_norm)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--codec", default="mp4v")
    parser.add_argument("--asset-gain", type=float, default=0.88)
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--allow-track-hold", action="store_true")
    parser.add_argument("--preview-only", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        input_video=args.input,
        asset=args.asset,
        output_video=args.output,
        debug_video=args.debug_output,
        trajectory_output=args.trajectory_output,
        report_output=args.report_output,
        mask_output_dir=args.mask_output_dir,
        occluder_mask_dir=args.occluder_mask_dir,
        object_mask_dir=args.object_mask_dir,
        mode=args.mode,
        center_norm=_pair(args.center),
        size_norm=_pair(args.size),
        rotation_deg=args.rotation,
        keyframes_path=args.keyframes,
        write_budget_keyframes_path=args.write_budget_keyframes,
        asset_anchor=args.asset_anchor,
        host_mask_dir=args.host_mask_dir,
        track_roi_norm=_quad(args.track_roi),
        fail_on_track_lost=not args.allow_track_hold,
        max_frames=args.max_frames,
        codec=args.codec,
        asset_gain=args.asset_gain,
        preserve_audio=not args.no_audio,
    )


def cli(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    if args.preview_only:
        path = preview_first_frame(config)
        print(f"Preview written to {path}")
        return 0
    result = run(config)
    print(f"Wrote {result.frames_written} frames to {result.output_video}")
    if result.debug_video:
        print(f"Debug overlay: {result.debug_video}")
    if result.warnings:
        print("Warnings:")
        for warning in result.warnings:
            print(f"- {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
