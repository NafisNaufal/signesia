"""Stage 1: frame-by-frame MediaPipe Holistic extraction.

The flow mirrors the implementation tables in ``docs/Skripsi.pdf`` pp. 62-75:
OpenCV metadata -> BGR/RGB conversion -> Holistic tracking -> five component
concatenation -> v0.2 ``.pose`` output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterator

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from ..pose_io import Pose, PoseBody, PoseHeader, PoseHeaderDimensions, make_component


mp_holistic = mp.solutions.holistic

RAW_COMPONENT_NAMES = (
    "POSE_LANDMARK",
    "FACE_LANDMARKS",
    "LEFT_HAND_LANDMARKS",
    "RIGHT_HAND_LANDMARKS",
    "POSE_WORLD_LANDMARKS",
)
RAW_LANDMARK_COUNTS = (33, 468, 21, 21, 33)
RAW_LANDMARK_COUNT = sum(RAW_LANDMARK_COUNTS)


@dataclass(frozen=True)
class ExtractionConfig:
    """Thesis-compatible Holistic configuration.

    ``additional_holistic_config`` is kept as a dict at the CLI boundary to
    preserve the thesis's ``--additional-config`` behavior.
    """

    additional_holistic_config: dict[str, Any] = field(
        default_factory=lambda: {"model_complexity": 1}
    )
    progress: bool = True


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    width: int
    height: int
    fps: float
    frames: int


def _body_points(component: Any, width: int, height: int, num: int) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce thesis ``body_points()`` (Skripsi.pdf, Tabel 5.13-5.14)."""

    if component is not None:
        landmarks = component.landmark
        data = np.array([[point.x * width, point.y * height, point.z] for point in landmarks], dtype=np.float32)
        confidence = np.array([point.visibility for point in landmarks], dtype=np.float32)
        return data, confidence
    return np.zeros((num, 3), dtype=np.float32), np.zeros(num, dtype=np.float32)


def _component_points(component: Any, width: int, height: int, num: int) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce binary component confidence for face and hands."""

    if component is not None:
        landmarks = component.landmark
        data = np.array([[point.x * width, point.y * height, point.z] for point in landmarks], dtype=np.float32)
        return data, np.ones(num, dtype=np.float32)
    return np.zeros((num, 3), dtype=np.float32), np.zeros(num, dtype=np.float32)


def _hand_colors(n: int) -> list[tuple[int, int, int]]:
    # The thesis uses the pose-format hand color table for visualization only;
    # the colors do not affect coordinates or confidence. Keep one stable
    # color per limb without adding a dependency on that external package.
    return [(255, 128, 0)] * n


def raw_holistic_header(width: int, height: int, face_points: int = 468) -> PoseHeader:
    """Build the five-component raw header in thesis order."""

    if face_points != 468:
        raise ValueError("The reproduction target requires exactly 468 face points")

    body_points = list(mp_holistic.PoseLandmark._member_names_)
    hand_points = list(mp_holistic.HandLandmark._member_names_)
    face_point_names = [str(index) for index in range(face_points)]
    body_limbs = [(int(a), int(b)) for a, b in mp_holistic.POSE_CONNECTIONS]
    face_limbs = [(int(a), int(b)) for a, b in mp_holistic.FACEMESH_TESSELATION]
    hand_limbs = [(int(a), int(b)) for a, b in mp_holistic.HAND_CONNECTIONS]

    components = [
        make_component("POSE_LANDMARK", body_points, body_limbs, (255, 0, 0)),
        make_component("FACE_LANDMARKS", face_point_names, face_limbs, (128, 0, 0)),
        make_component("LEFT_HAND_LANDMARKS", hand_points, hand_limbs, (255, 128, 0)),
        make_component("RIGHT_HAND_LANDMARKS", hand_points, hand_limbs, (255, 128, 0)),
        make_component("POSE_WORLD_LANDMARKS", body_points, body_limbs, (255, 0, 0)),
    ]
    header = PoseHeader(
        version=0.2,
        dimensions=PoseHeaderDimensions(width=int(width), height=int(height), depth=0),
        components=components,
    )
    if [component.name for component in components] != list(RAW_COMPONENT_NAMES):
        raise AssertionError("Raw component ordering changed")
    if [len(component.points) for component in components] != list(RAW_LANDMARK_COUNTS):
        raise AssertionError("Raw component counts changed")
    return header


def _iter_rgb_frames(cap: cv2.VideoCapture) -> Iterator[np.ndarray]:
    """Reproduce the thesis frame generator (Skripsi.pdf, Tabel 5.5)."""

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def extract_video(
    input_path: str | Path,
    *,
    additional_holistic_config: dict[str, Any] | None = None,
    progress: bool = True,
) -> tuple[Pose, VideoMetadata, dict[str, int]]:
    """Extract one video into a raw 576-point :class:`Pose`.

    No reduction, interpolation, normalization, or evaluation is performed in
    this function. ``missing_components`` counts frames for which each whole
    component was absent (all confidence values zero).
    """

    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    header = raw_holistic_header(width, height)
    config = dict(additional_holistic_config or {"model_complexity": 1})
    if "static_image_mode" not in config:
        config["static_image_mode"] = False

    coordinates: list[np.ndarray] = []
    confidences: list[np.ndarray] = []
    missing_components = {name: 0 for name in RAW_COMPONENT_NAMES}

    holistic = mp_holistic.Holistic(**config)
    try:
        for frame in tqdm(_iter_rgb_frames(cap), disable=not progress, desc=path.name, unit="frame"):
            results = holistic.process(frame)
            body_data, body_conf = _body_points(results.pose_landmarks, width, height, 33)
            face_data, face_conf = _component_points(results.face_landmarks, width, height, 468)
            left_data, left_conf = _component_points(results.left_hand_landmarks, width, height, 21)
            right_data, right_conf = _component_points(results.right_hand_landmarks, width, height, 21)
            world_data, world_conf = _body_points(results.pose_world_landmarks, width, height, 33)

            frame_data = np.concatenate([body_data, face_data, left_data, right_data, world_data], axis=0)
            frame_conf = np.concatenate([body_conf, face_conf, left_conf, right_conf, world_conf], axis=0)
            coordinates.append(frame_data)
            confidences.append(frame_conf)

            component_confidences = (body_conf, face_conf, left_conf, right_conf, world_conf)
            for name, component_confidence in zip(RAW_COMPONENT_NAMES, component_confidences):
                if not np.any(component_confidence > 0):
                    missing_components[name] += 1
    finally:
        holistic.close()

    if not coordinates:
        raise ValueError(f"Video contains no readable frames: {path}")

    data = np.expand_dims(np.stack(coordinates), axis=1)
    confidence = np.expand_dims(np.stack(confidences), axis=1)
    pose = Pose(header=header, body=PoseBody(fps=fps, data=data, confidence=confidence))
    metadata = VideoMetadata(path=str(path), width=width, height=height, fps=fps, frames=data.shape[0])
    return pose, metadata, missing_components


def extract_video_to_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    additional_holistic_config: dict[str, Any] | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    """Extract one video and write its raw `.pose` plus a JSON-like report."""

    pose, metadata, missing_components = extract_video(
        input_path,
        additional_holistic_config=additional_holistic_config,
        progress=progress,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pose.write_file(str(destination))
    return {
        "input": metadata.path,
        "output": str(destination),
        "width": metadata.width,
        "height": metadata.height,
        "fps": metadata.fps,
        "frames": metadata.frames,
        "data_shape": list(pose.body.data.shape),
        "confidence_shape": list(pose.body.confidence.shape),
        "landmarks": pose.header.total_points,
        "missing_components": missing_components,
    }


def parse_additional_config(config: str | None) -> dict[str, Any]:
    """Parse the thesis CLI's comma-separated ``key=value`` string."""

    if not config:
        return {}
    entries = config.split(",")

    def parse_value(value: str) -> Any:
        try:
            return int(value)
        except ValueError:
            pass
        try:
            return float(value)
        except ValueError:
            pass
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False
        return value

    parsed: dict[str, Any] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Invalid additional config entry: {entry!r}")
        key, value = entry.split("=", 1)
        parsed[key] = parse_value(value)
    return parsed
