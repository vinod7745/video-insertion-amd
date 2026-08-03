"""Pure geometry helpers shared by reconstruction and Blender rendering."""

from __future__ import annotations

import numpy as np


def intersect_pixel_with_plane(
    intrinsics: np.ndarray,
    camera_to_world: np.ndarray,
    plane_normal: np.ndarray,
    plane_offset: float,
    pixel_u: float,
    pixel_v: float,
) -> tuple[np.ndarray, float]:
    """Back-project an image pixel and intersect its ray with a world-space plane."""
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    camera_to_world = np.asarray(camera_to_world, dtype=np.float64)
    normal = np.asarray(plane_normal, dtype=np.float64)

    if intrinsics.shape != (3, 3):
        raise ValueError("intrinsics must be a 3x3 matrix")
    if camera_to_world.shape != (4, 4):
        raise ValueError("camera_to_world must be a 4x4 matrix")
    if normal.shape != (3,):
        raise ValueError("plane_normal must have three components")

    normal_norm = np.linalg.norm(normal)
    if normal_norm <= 1e-12:
        raise ValueError("plane_normal cannot be zero")
    normal = normal / normal_norm
    normalized_offset = float(plane_offset) / normal_norm

    pixel = np.array([pixel_u, pixel_v, 1.0], dtype=np.float64)
    ray_camera = np.linalg.solve(intrinsics, pixel)
    ray_world = camera_to_world[:3, :3] @ ray_camera
    origin_world = camera_to_world[:3, 3]

    denominator = float(normal @ ray_world)
    if abs(denominator) <= 1e-10:
        raise ValueError("pixel ray is parallel to the support plane")

    distance = -float(normal @ origin_world + normalized_offset) / denominator
    if distance <= 0:
        raise ValueError("support-plane intersection is behind the camera")

    return origin_world + distance * ray_world, distance


def opencv_camera_to_blender(camera_to_world: np.ndarray) -> np.ndarray:
    """Convert an OpenCV cam-to-world pose to a Blender camera matrix."""
    camera_to_world = np.asarray(camera_to_world, dtype=np.float64)
    if camera_to_world.shape != (4, 4):
        raise ValueError("camera_to_world must be a 4x4 matrix")

    # OpenCV camera axes are +X right, +Y down, +Z forward. Blender cameras use
    # +X right, +Y up, and look along local -Z.
    axis_conversion = np.diag([1.0, -1.0, -1.0])
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = camera_to_world[:3, :3] @ axis_conversion
    result[:3, 3] = camera_to_world[:3, 3]
    return result


def project_world_point(
    point_world: np.ndarray,
    intrinsics: np.ndarray,
    camera_to_world: np.ndarray,
) -> np.ndarray:
    """Project one world-space point into an OpenCV camera."""
    point_world = np.asarray(point_world, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    camera_to_world = np.asarray(camera_to_world, dtype=np.float64)

    world_to_camera = np.linalg.inv(camera_to_world)
    point_camera = world_to_camera[:3, :3] @ point_world + world_to_camera[:3, 3]
    if point_camera[2] <= 0:
        raise ValueError("point is behind the camera")

    homogeneous = intrinsics @ point_camera
    return homogeneous[:2] / homogeneous[2]


def z_depth_to_ray_depth(
    depth_z: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Convert OpenCV camera-Z depth to distance from the camera center."""
    depth_z = np.asarray(depth_z, dtype=np.float32)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if depth_z.ndim != 2:
        raise ValueError("depth_z must be a two-dimensional array")
    if intrinsics.shape != (3, 3):
        raise ValueError("intrinsics must be a 3x3 matrix")

    height, width = depth_z.shape
    pixel_u, pixel_v = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    normalized_x = (pixel_u - float(intrinsics[0, 2])) / float(intrinsics[0, 0])
    normalized_y = (pixel_v - float(intrinsics[1, 2])) / float(intrinsics[1, 1])
    ray_norm = np.sqrt(normalized_x**2 + normalized_y**2 + 1.0)
    return depth_z * ray_norm


def depth_visibility_mask(
    object_ray_depth: np.ndarray,
    scene_ray_depth: np.ndarray,
    object_support: np.ndarray,
    scene_valid: np.ndarray | None = None,
    *,
    absolute_tolerance: float = 0.05,
    relative_tolerance: float = 0.02,
    show_object_on_unknown: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve per-pixel visibility between rendered and reconstructed depth.

    Returns ``(visible_object, scene_occluder, unknown_scene)``. Scene geometry
    wins only when it is clearly closer than the rendered object. Unknown scene
    depth is conservative by default and keeps the original frame visible.
    """
    object_depth = np.asarray(object_ray_depth, dtype=np.float32)
    scene_depth = np.asarray(scene_ray_depth, dtype=np.float32)
    support = np.asarray(object_support, dtype=bool)
    if object_depth.shape != scene_depth.shape or object_depth.shape != support.shape:
        raise ValueError("depth and support arrays must have identical shapes")
    if absolute_tolerance < 0 or relative_tolerance < 0:
        raise ValueError("depth tolerances cannot be negative")

    object_valid = support & np.isfinite(object_depth) & (object_depth > 0)
    if scene_valid is None:
        scene_valid_array = np.isfinite(scene_depth) & (scene_depth > 0)
    else:
        scene_valid_array = (
            np.asarray(scene_valid, dtype=bool)
            & np.isfinite(scene_depth)
            & (scene_depth > 0)
        )
        if scene_valid_array.shape != support.shape:
            raise ValueError("scene_valid must match the depth shape")

    tolerance = absolute_tolerance + relative_tolerance * object_depth
    scene_occluder = (
        object_valid
        & scene_valid_array
        & (scene_depth + tolerance < object_depth)
    )
    unknown_scene = object_valid & ~scene_valid_array
    visible_object = object_valid & ~scene_occluder
    if not show_object_on_unknown:
        visible_object &= ~unknown_scene
    return visible_object, scene_occluder, unknown_scene


def semantic_occlusion_mask(
    object_ray_depth: np.ndarray,
    scene_ray_depth: np.ndarray,
    object_support: np.ndarray,
    semantic_mask: np.ndarray,
    scene_valid: np.ndarray | None = None,
    *,
    absolute_tolerance: float = 0.05,
    relative_tolerance: float = 0.02,
    front_fraction_threshold: float = 0.55,
    minimum_depth_samples: int = 32,
    unknown_is_foreground: bool = True,
) -> tuple[np.ndarray, dict[str, float | int | bool | str | None]]:
    """Order one coherent semantic foreground mask against a rendered object.

    Depth is used to make a robust object-level ordering decision, not to cut
    the rendered object with noisy per-pixel scene depth. If the tracked object
    is in front, its complete overlap with the render becomes an occluder.
    """
    object_depth = np.asarray(object_ray_depth, dtype=np.float32)
    scene_depth = np.asarray(scene_ray_depth, dtype=np.float32)
    support = np.asarray(object_support, dtype=bool)
    semantic = np.asarray(semantic_mask, dtype=bool)
    if not (
        object_depth.shape
        == scene_depth.shape
        == support.shape
        == semantic.shape
    ):
        raise ValueError("depth, support, and semantic arrays must have identical shapes")
    if not 0 <= front_fraction_threshold <= 1:
        raise ValueError("front_fraction_threshold must be between 0 and 1")
    if minimum_depth_samples < 1:
        raise ValueError("minimum_depth_samples must be positive")

    overlap = support & semantic
    object_valid = np.isfinite(object_depth) & (object_depth > 0)
    if scene_valid is None:
        valid_scene = np.isfinite(scene_depth) & (scene_depth > 0)
    else:
        valid_scene = (
            np.asarray(scene_valid, dtype=bool)
            & np.isfinite(scene_depth)
            & (scene_depth > 0)
        )
    valid_overlap = overlap & object_valid & valid_scene
    sample_count = int(valid_overlap.sum())
    overlap_count = int(overlap.sum())

    median_delta = None
    front_fraction = None
    if sample_count >= minimum_depth_samples:
        tolerance = (
            absolute_tolerance
            + relative_tolerance * object_depth[valid_overlap]
        )
        deltas = scene_depth[valid_overlap] - object_depth[valid_overlap]
        median_delta = float(np.median(deltas))
        front_fraction = float(np.mean(deltas + tolerance < 0))
        foreground = front_fraction >= front_fraction_threshold
        decision = "scene_foreground" if foreground else "rendered_object_foreground"
    else:
        foreground = unknown_is_foreground and overlap_count > 0
        decision = "insufficient_depth_scene_foreground" if foreground else "insufficient_depth_rendered_object_foreground"

    occluder = overlap if foreground else np.zeros_like(overlap)
    diagnostics: dict[str, float | int | bool | str | None] = {
        "overlap_pixels": overlap_count,
        "valid_depth_samples": sample_count,
        "median_scene_minus_object_depth": median_delta,
        "scene_front_fraction": front_fraction,
        "semantic_foreground": bool(foreground),
        "decision": decision,
    }
    return occluder, diagnostics


def blender_camera_parameters(
    intrinsics: np.ndarray,
    width: int,
    height: int,
    sensor_width_mm: float = 36.0,
) -> dict[str, float]:
    """Convert an OpenCV intrinsic matrix to exact Blender camera settings.

    Blender can represent unequal ``fx`` and ``fy`` through render pixel aspect.
    The returned shifts follow Blender's horizontal sensor-fit convention.
    """
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("intrinsics must be a 3x3 matrix")
    if width <= 0 or height <= 0 or sensor_width_mm <= 0:
        raise ValueError("camera dimensions and sensor width must be positive")
    fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
    cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
    if fx <= 0 or fy <= 0:
        raise ValueError("focal lengths must be positive")
    pixel_aspect_y = fy / fx
    view_factor_pixels = float(width)
    return {
        "lens_mm": fx * sensor_width_mm / view_factor_pixels,
        "sensor_width_mm": sensor_width_mm,
        "pixel_aspect_x": 1.0,
        "pixel_aspect_y": pixel_aspect_y,
        "shift_x": ((width - 1.0) / 2.0 - cx) / view_factor_pixels,
        "shift_y": (
            (cy - (height - 1.0) / 2.0)
            / view_factor_pixels
            * pixel_aspect_y
        ),
    }
