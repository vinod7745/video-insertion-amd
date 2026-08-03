"""Camera and calibration interpolation for a complete source-video timeline."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def source_frame_index(path: str | Path, fallback: int) -> int:
    match = re.search(r"_(\d+)$", Path(str(path)).stem)
    return int(match.group(1)) if match else fallback


def rotation_matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a normalized WXYZ quaternion."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("rotation must be a 3x3 matrix")
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quaternion = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        diagonal = np.diag(matrix)
        axis = int(np.argmax(diagonal))
        if axis == 0:
            scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quaternion = np.array(
                [
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                ]
            )
        elif axis == 1:
            scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quaternion = np.array(
                [
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                ]
            )
        else:
            scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quaternion = np.array(
                [
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    return quaternion / np.linalg.norm(quaternion)


def quaternion_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError("quaternion must have four WXYZ components")
    quaternion = quaternion / np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quaternion_slerp(
    first: np.ndarray,
    second: np.ndarray,
    fraction: float,
) -> np.ndarray:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first /= np.linalg.norm(first)
    second /= np.linalg.norm(second)
    dot = float(first @ second)
    if dot < 0:
        second = -second
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        result = first + fraction * (second - first)
        return result / np.linalg.norm(result)
    angle = np.arccos(dot)
    sin_angle = np.sin(angle)
    return (
        np.sin((1.0 - fraction) * angle) / sin_angle * first
        + np.sin(fraction * angle) / sin_angle * second
    )


def quaternion_multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Multiply normalized WXYZ quaternions."""
    w1, x1, y1, z1 = np.asarray(first, dtype=np.float64)
    w2, x2, y2, z2 = np.asarray(second, dtype=np.float64)
    result = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    return result / np.linalg.norm(result)


def quaternion_conjugate(quaternion: np.ndarray) -> np.ndarray:
    result = np.asarray(quaternion, dtype=np.float64).copy()
    result[1:] *= -1.0
    return result / np.linalg.norm(result)


def quaternion_log_vector(quaternion: np.ndarray) -> np.ndarray:
    """Return the vector part of the logarithm of a unit quaternion."""
    value = np.asarray(quaternion, dtype=np.float64)
    value /= np.linalg.norm(value)
    if value[0] < 0:
        value = -value
    vector_norm = float(np.linalg.norm(value[1:]))
    if vector_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    half_angle = np.arctan2(vector_norm, float(value[0]))
    return value[1:] * (half_angle / vector_norm)


def quaternion_exp_vector(vector: np.ndarray) -> np.ndarray:
    """Exponentiate a pure quaternion represented by its three-vector."""
    value = np.asarray(vector, dtype=np.float64)
    half_angle = float(np.linalg.norm(value))
    if half_angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return np.concatenate(
        ([np.cos(half_angle)], value * (np.sin(half_angle) / half_angle))
    )


def continuous_quaternions(quaternions: list[np.ndarray]) -> list[np.ndarray]:
    """Choose quaternion signs so adjacent keyframes stay on the short arc."""
    result = [np.asarray(quaternions[0], dtype=np.float64)]
    for quaternion in quaternions[1:]:
        value = np.asarray(quaternion, dtype=np.float64)
        if float(result[-1] @ value) < 0:
            value = -value
        result.append(value)
    return result


def quaternion_squad_controls(quaternions: list[np.ndarray]) -> list[np.ndarray]:
    """Compute Shoemake SQUAD controls for continuous angular velocity."""
    values = continuous_quaternions(quaternions)
    controls = [values[0].copy()]
    for index in range(1, len(values) - 1):
        inverse = quaternion_conjugate(values[index])
        previous_local = quaternion_multiply(inverse, values[index - 1])
        next_local = quaternion_multiply(inverse, values[index + 1])
        tangent = -0.25 * (
            quaternion_log_vector(previous_local)
            + quaternion_log_vector(next_local)
        )
        control = quaternion_multiply(
            values[index], quaternion_exp_vector(tangent)
        )
        if float(control @ values[index]) < 0:
            control = -control
        controls.append(control)
    controls.append(values[-1].copy())
    return controls


def quaternion_squad(
    first: np.ndarray,
    second: np.ndarray,
    first_control: np.ndarray,
    second_control: np.ndarray,
    fraction: float,
) -> np.ndarray:
    endpoints = quaternion_slerp(first, second, fraction)
    controls = quaternion_slerp(first_control, second_control, fraction)
    return quaternion_slerp(
        endpoints,
        controls,
        2.0 * fraction * (1.0 - fraction),
    )


def project_to_rotation_matrix(
    rotation: np.ndarray,
    maximum_correction: float = 0.02,
) -> np.ndarray:
    """Project a near-rotation onto SO(3), rejecting invalid/reflected inputs."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("rotation must be a 3x3 matrix")
    if np.linalg.det(matrix) <= 0:
        raise ValueError("rotation contains a reflection or singular transform")
    left, _, right_t = np.linalg.svd(matrix)
    projected = left @ right_t
    if np.linalg.det(projected) < 0:
        left[:, -1] *= -1
        projected = left @ right_t
    correction = float(np.linalg.norm(projected - matrix, ord="fro"))
    if correction > maximum_correction:
        raise ValueError(
            f"camera rotation is too far from SO(3); correction={correction:.6f}"
        )
    return projected


def validate_keyframes(key_indices: np.ndarray, frame_count: int) -> np.ndarray:
    indices = np.asarray(key_indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) < 2:
        raise ValueError("at least two keyframe indices are required")
    if np.any(np.diff(indices) <= 0):
        raise ValueError("keyframe indices must be strictly increasing")
    if indices[0] < 0 or indices[-1] >= frame_count:
        raise ValueError("keyframe indices fall outside the source timeline")
    return indices


def interpolation_segment(
    key_indices: np.ndarray,
    frame_index: int,
) -> tuple[int, int, float]:
    if frame_index <= key_indices[0]:
        return 0, 0, 0.0
    if frame_index >= key_indices[-1]:
        last = len(key_indices) - 1
        return last, last, 0.0
    right = int(np.searchsorted(key_indices, frame_index, side="right"))
    left = right - 1
    fraction = (frame_index - key_indices[left]) / (
        key_indices[right] - key_indices[left]
    )
    return left, right, float(fraction)


def camera_translation_tangents(
    translations: np.ndarray,
    key_indices: np.ndarray,
) -> np.ndarray:
    """Estimate world-space velocity at each keyframe in units per frame."""
    points = np.asarray(translations, dtype=np.float64)
    times = np.asarray(key_indices, dtype=np.float64)
    tangents = np.empty_like(points)
    tangents[0] = (points[1] - points[0]) / (times[1] - times[0])
    tangents[-1] = (points[-1] - points[-2]) / (times[-1] - times[-2])
    for index in range(1, len(points) - 1):
        tangents[index] = (points[index + 1] - points[index - 1]) / (
            times[index + 1] - times[index - 1]
        )
    return tangents


def cubic_hermite_translation(
    first: np.ndarray,
    second: np.ndarray,
    first_tangent: np.ndarray,
    second_tangent: np.ndarray,
    duration: float,
    fraction: float,
) -> np.ndarray:
    fraction_squared = fraction * fraction
    fraction_cubed = fraction_squared * fraction
    h00 = 2.0 * fraction_cubed - 3.0 * fraction_squared + 1.0
    h10 = fraction_cubed - 2.0 * fraction_squared + fraction
    h01 = -2.0 * fraction_cubed + 3.0 * fraction_squared
    h11 = fraction_cubed - fraction_squared
    return (
        h00 * first
        + h10 * duration * first_tangent
        + h01 * second
        + h11 * duration * second_tangent
    )


def interpolate_camera_poses(
    key_poses: np.ndarray,
    key_indices: np.ndarray,
    frame_count: int,
    mode: str = "smooth",
) -> np.ndarray:
    poses = np.asarray(key_poses, dtype=np.float64)
    indices = validate_keyframes(key_indices, frame_count)
    if poses.shape != (len(indices), 4, 4):
        raise ValueError("key_poses must have shape (keyframes, 4, 4)")
    rotations = [project_to_rotation_matrix(pose[:3, :3]) for pose in poses]
    if mode not in {"linear", "smooth"}:
        raise ValueError("pose interpolation mode must be linear or smooth")
    quaternions = continuous_quaternions(
        [rotation_matrix_to_quaternion(rotation) for rotation in rotations]
    )
    controls = quaternion_squad_controls(quaternions)
    tangents = camera_translation_tangents(poses[:, :3, 3], indices)
    poses = poses.copy()
    poses[:, :3, :3] = rotations
    result = np.repeat(np.eye(4, dtype=np.float64)[None], frame_count, axis=0)
    for frame_index in range(frame_count):
        left, right, fraction = interpolation_segment(indices, frame_index)
        if left == right:
            result[frame_index] = poses[left]
            continue
        if mode == "smooth":
            quaternion = quaternion_squad(
                quaternions[left],
                quaternions[right],
                controls[left],
                controls[right],
                fraction,
            )
            translation = cubic_hermite_translation(
                poses[left, :3, 3],
                poses[right, :3, 3],
                tangents[left],
                tangents[right],
                float(indices[right] - indices[left]),
                fraction,
            )
        else:
            quaternion = quaternion_slerp(
                quaternions[left], quaternions[right], fraction
            )
            translation = (
                (1.0 - fraction) * poses[left, :3, 3]
                + fraction * poses[right, :3, 3]
            )
        result[frame_index, :3, :3] = quaternion_to_rotation_matrix(quaternion)
        result[frame_index, :3, 3] = translation
    return result


def scale_intrinsics(
    intrinsics: np.ndarray,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> np.ndarray:
    source_width, source_height = source_size
    target_width, target_height = target_size
    scale = np.diag(
        [target_width / source_width, target_height / source_height, 1.0]
    )
    return scale @ np.asarray(intrinsics, dtype=np.float64)


def interpolate_intrinsics(
    key_intrinsics: np.ndarray,
    key_indices: np.ndarray,
    frame_count: int,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
    mode: str = "median",
) -> np.ndarray:
    intrinsics = np.asarray(key_intrinsics, dtype=np.float64)
    indices = validate_keyframes(key_indices, frame_count)
    if intrinsics.shape != (len(indices), 3, 3):
        raise ValueError("key_intrinsics must have shape (keyframes, 3, 3)")
    scaled = np.stack(
        [scale_intrinsics(matrix, source_size, target_size) for matrix in intrinsics]
    )
    if mode == "median":
        median = np.median(scaled, axis=0)
        median[2] = [0.0, 0.0, 1.0]
        return np.repeat(median[None], frame_count, axis=0)
    if mode != "interpolate":
        raise ValueError("intrinsics mode must be median or interpolate")
    result = np.empty((frame_count, 3, 3), dtype=np.float64)
    for frame_index in range(frame_count):
        left, right, fraction = interpolation_segment(indices, frame_index)
        result[frame_index] = (
            (1.0 - fraction) * scaled[left] + fraction * scaled[right]
        )
    return result
