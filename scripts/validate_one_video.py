"""Validate a raw .pose file against its source video's frame metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from bisindo_reproduction.extraction.holistic import RAW_LANDMARK_COUNT
from bisindo_reproduction.pose_io import Pose


def validate(video_path: Path, pose_path: Path) -> dict[str, object]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = float(cap.get(cv2.CAP_PROP_FPS))
        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()

    pose = Pose.from_file(str(pose_path))
    data_shape = tuple(int(value) for value in pose.body.data.shape)
    confidence_shape = tuple(int(value) for value in pose.body.confidence.shape)
    checks = {
        "frame_count_matches": data_shape[0] == video_frames,
        "landmark_count_is_576": data_shape[2] == RAW_LANDMARK_COUNT,
        "coordinate_shape_is_valid": data_shape[1:] == (1, RAW_LANDMARK_COUNT, 3),
        "confidence_shape_is_valid": confidence_shape == (data_shape[0], 1, RAW_LANDMARK_COUNT),
        "dimensions_match_video": (
            pose.header.dimensions.width == video_width
            and pose.header.dimensions.height == video_height
        ),
        "fps_matches_video": abs(pose.body.fps - video_fps) < 1e-5,
    }
    report: dict[str, object] = {
        "video": str(video_path),
        "pose": str(pose_path),
        "video_frames": video_frames,
        "pose_frames": data_shape[0],
        "video_fps": video_fps,
        "pose_fps": pose.body.fps,
        "video_dimensions": [video_width, video_height],
        "pose_dimensions": [pose.header.dimensions.width, pose.header.dimensions.height],
        "data_shape": list(data_shape),
        "confidence_shape": list(confidence_shape),
        "landmark_count": data_shape[2],
        "zero_confidence_values": int((pose.body.confidence == 0).sum()),
        "checks": checks,
        "valid": all(checks.values()),
    }
    if not report["valid"]:
        raise AssertionError(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--pose", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = validate(args.video, args.pose)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
