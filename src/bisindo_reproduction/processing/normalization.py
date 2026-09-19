"""Stage 4: shoulder-width normalization from ``Pose.normalize``.

Source: ``docs/Skripsi.pdf`` pp. 57-59 and pp. 97-101 (Tabel 4.28-4.30 and
Tabel 5.36-5.37).  The operation intentionally follows the upstream
``pose-format`` implementation, including its masked-array behavior and lack
of a special case for zero mean shoulder distance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..pose_io import Pose


BODY_COMPONENT = "POSE_LANDMARK"
RIGHT_SHOULDER = "RIGHT_SHOULDER"
LEFT_SHOULDER = "LEFT_SHOULDER"


def shoulder_indices(pose: Pose) -> tuple[int, int]:
    """Return global point indices in the thesis p1 (right), p2 (left) order."""

    return (
        pose.header.get_point_index(BODY_COMPONENT, RIGHT_SHOULDER),
        pose.header.get_point_index(BODY_COMPONENT, LEFT_SHOULDER),
    )


def normalization_parameters(pose: Pose, *, scale_factor: float = 1.0) -> dict[str, Any]:
    """Calculate the exact center, mean shoulder distance, and scale."""

    right_index, left_index = shoulder_indices(pose)
    transposed = pose.body.points_perspective()
    right = transposed[right_index]
    left = transposed[left_index]
    center = ((left + right) / 2).mean(axis=(0, 1))
    shoulder_distance = ma_distance(left, right).mean()
    scale = scale_factor / shoulder_distance
    return {
        "right_shoulder_index": right_index,
        "left_shoulder_index": left_index,
        "center": np.asarray(center).tolist(),
        "mean_shoulder_distance": float(shoulder_distance),
        "scale_factor": float(scale_factor),
        "scale": float(scale),
    }


def ma_distance(first: Any, second: Any) -> Any:
    """Batch Euclidean distance, retaining NumPy masked-array semantics."""

    squared = (first - second) ** 2
    return squared.sum(axis=-1) ** 0.5


def normalize_pose(pose: Pose, *, scale_factor: float = 1.0) -> Pose:
    """Normalize a pose in place and return it, as ``Pose.normalize`` does."""

    right_index, left_index = shoulder_indices(pose)
    transposed = pose.body.points_perspective()
    right = transposed[right_index]
    left = transposed[left_index]

    center = ((left + right) / 2).mean(axis=(0, 1))
    pose.body.data -= center
    mean_distance = ma_distance(right, left).mean()
    scale = scale_factor / mean_distance
    pose.body.data = pose.body.data * scale
    return pose


def normalize_pose_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    scale_factor: float = 1.0,
) -> dict[str, Any]:
    source = Pose.from_file(str(input_path))
    parameters = normalization_parameters(source, scale_factor=scale_factor)
    normalized = normalize_pose(source, scale_factor=scale_factor)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    normalized.write_file(str(destination))
    return {
        "input": str(input_path),
        "output": str(output_path),
        "frames": int(normalized.body.data.shape[0]),
        "fps": normalized.body.fps,
        "landmarks": normalized.header.total_points,
        **parameters,
    }
