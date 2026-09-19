"""Raw-stage visual inspection utilities.

The renderer only overlays the image-plane components from a raw ``.pose``
file.  Pose-world points are retained in the file for reproduction fidelity,
but are not drawn on the camera image because their coordinate frame is
different.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from ..pose_io import Pose, PoseHeader


def draw_pose_overlay(
    frame: np.ndarray,
    coordinates: np.ndarray,
    confidence: np.ndarray,
    header: PoseHeader,
    *,
    confidence_threshold: float = 0.0,
) -> np.ndarray:
    """Draw image-plane raw landmarks onto a BGR frame.

    ``coordinates`` is one person's ``(points, 3)`` array and ``confidence``
    is the matching ``(points,)`` vector.  Component colours are interpreted
    as RGB in the header and converted to OpenCV's BGR order.
    """

    image = np.asarray(frame).copy()
    points = np.asarray(coordinates)
    scores = np.asarray(confidence)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected a BGR image with shape (H, W, 3), got {image.shape}")
    if points.shape != (header.total_points, 3):
        raise ValueError(f"Expected coordinates ({header.total_points}, 3), got {points.shape}")
    if scores.shape != (header.total_points,):
        raise ValueError(f"Expected confidence ({header.total_points},), got {scores.shape}")

    offset = 0
    for component in header.components:
        end = offset + len(component.points)
        if component.name != "POSE_WORLD_LANDMARKS":
            rgb = component.colors[0] if component.colors else (0, 255, 0)
            color = tuple(int(value) for value in reversed(rgb))
            visible = scores[offset:end] > confidence_threshold
            for first, second in component.limbs:
                first_index = offset + first
                second_index = offset + second
                if visible[first] and visible[second]:
                    p1 = tuple(int(round(value)) for value in points[first_index, :2])
                    p2 = tuple(int(round(value)) for value in points[second_index, :2])
                    cv2.line(image, p1, p2, color, 2, lineType=cv2.LINE_AA)
            for point, is_visible in zip(points[offset:end], visible):
                if is_visible:
                    center = tuple(int(round(value)) for value in point[:2])
                    cv2.circle(image, center, 3, color, -1, lineType=cv2.LINE_AA)
        offset = end
    return image


def _read_video_frames(video_path: Path, frame_indices: set[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frames: dict[int, np.ndarray] = {}
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index in frame_indices:
                frames[index] = frame
            if index > max(frame_indices, default=-1):
                break
            index += 1
    finally:
        cap.release()
    return frames


def render_contact_sheet(
    video_path: str | Path,
    pose_path: str | Path,
    output_path: str | Path,
    *,
    frame_indices: Iterable[int] | None = None,
    max_width: int = 640,
) -> list[int]:
    """Render source/overlay pairs for selected frames into one PNG sheet."""

    video = Path(video_path)
    pose = Pose.from_file(str(pose_path))
    frame_count = pose.body.data.shape[0]
    indices = sorted(
        {int(index) for index in (frame_indices or np.linspace(0, frame_count - 1, 5, dtype=int))}
    )
    if not indices or indices[0] < 0 or indices[-1] >= frame_count:
        raise ValueError(f"Frame indices must be within [0, {frame_count - 1}]")

    source_frames = _read_video_frames(video, set(indices))
    if set(source_frames) != set(indices):
        raise ValueError(f"Could not read all requested frames from {video}: {indices}")

    rows: list[np.ndarray] = []
    for index in indices:
        source = source_frames[index]
        overlay = draw_pose_overlay(
            source,
            pose.body.data.data[index, 0],
            pose.body.confidence[index, 0],
            pose.header,
        )
        pair = np.concatenate([source, overlay], axis=1)
        cv2.putText(
            pair,
            f"frame {index} | source / raw overlay",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            lineType=cv2.LINE_AA,
        )
        scale = min(1.0, max_width / pair.shape[1])
        if scale < 1.0:
            pair = cv2.resize(pair, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rows.append(pair)

    sheet_width = max(row.shape[1] for row in rows)
    sheet = np.zeros(
        (sum(row.shape[0] for row in rows), sheet_width, 3),
        dtype=np.uint8,
    )
    offset = 0
    for row in rows:
        sheet[offset : offset + row.shape[0], : row.shape[1]] = row
        offset += row.shape[0]
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), sheet):
        raise IOError(f"Could not write visualization: {destination}")
    return indices
