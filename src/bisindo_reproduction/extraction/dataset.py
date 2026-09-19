"""Resumable dataset-level raw extraction runner."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm

from .holistic import RAW_LANDMARK_COUNT, extract_video_to_file, parse_additional_config
from ..pose_io import Pose


def _video_metadata(path: Path) -> tuple[int, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()


def _valid_raw_pose(path: Path, video_path: Path) -> bool:
    try:
        pose = Pose.from_file(str(path))
        expected_frames, expected_fps = _video_metadata(video_path)
        return (
            pose.header.total_points == RAW_LANDMARK_COUNT
            and pose.body.data.ndim == 4
            and pose.body.data.shape[1:] == (1, RAW_LANDMARK_COUNT, 3)
            and pose.body.confidence.shape == pose.body.data.shape[:3]
            and pose.body.data.shape[0] == expected_frames
            and abs(pose.body.fps - expected_fps) < 1e-5
        )
    except Exception:  # noqa: BLE001 - invalid existing output is reprocessed
        return False


def extract_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    additional_holistic_config: dict[str, Any] | None = None,
    force: bool = False,
    log_path: str | Path = "results/extraction_log.jsonl",
    progress: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    source_dir = Path(input_dir)
    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(source_dir.glob("*.mp4"))
    if limit is not None:
        paths = paths[:limit]
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    with log_path.open("w", encoding="utf-8") as log_stream:
        iterator = tqdm(paths, desc="Extracting videos", unit="file", disable=not progress)
        for video_path in iterator:
            output_path = destination_dir / f"{video_path.stem}.pose"
            try:
                if output_path.exists() and not force and _valid_raw_pose(output_path, video_path):
                    pose = Pose.from_file(str(output_path))
                    record = {
                        "input": str(video_path),
                        "output": str(output_path),
                        "status": "skipped",
                        "frames": int(pose.body.data.shape[0]),
                        "fps": pose.body.fps,
                        "data_shape": list(pose.body.data.shape),
                        "confidence_shape": list(pose.body.confidence.shape),
                        "landmarks": pose.header.total_points,
                        "missing_components": {},
                    }
                else:
                    record = extract_video_to_file(
                        video_path,
                        output_path,
                        additional_holistic_config=additional_holistic_config,
                        progress=False,
                    )
                    record["status"] = "success"
            except Exception as exc:  # noqa: BLE001 - isolate one bad file
                record = {
                    "input": str(video_path),
                    "output": str(output_path),
                    "status": "failed",
                    "error": str(exc),
                }
            records.append(record)
            log_stream.write(json.dumps(record, sort_keys=True) + "\n")
            log_stream.flush()

    successful = [record for record in records if record["status"] in {"success", "skipped"}]
    shape_distribution = Counter(
        str(tuple(record.get("data_shape", (record.get("frames"), 1, record.get("landmarks"), 3))))
        for record in successful
        if record.get("landmarks") is not None
    )
    missing_totals: Counter[str] = Counter()
    for record in successful:
        for component, count in record.get("missing_components", {}).items():
            missing_totals[component] += int(count)
    summary = {
        "input_dir": str(source_dir),
        "output_dir": str(destination_dir),
        "input_files": len(paths),
        "succeeded": sum(record["status"] == "success" for record in records),
        "skipped": sum(record["status"] == "skipped" for record in records),
        "failed": sum(record["status"] == "failed" for record in records),
        "total_frames": sum(record.get("frames", 0) for record in successful),
        "raw_landmark_shape_distribution": dict(shape_distribution),
        "missing_component_frames": dict(missing_totals),
        "log": str(log_path),
        "failures": [record for record in records if record["status"] == "failed"],
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract all videos to raw 576-point .pose files")
    parser.add_argument("input_dir", type=str)
    parser.add_argument("output_dir", type=str)
    parser.add_argument("--additional-config", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log", type=str, default="results/extraction_log.jsonl")
    parser.add_argument("--summary", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    summary = extract_dataset(
        args.input_dir,
        args.output_dir,
        additional_holistic_config=parse_additional_config(args.additional_config),
        force=args.force,
        log_path=args.log,
        progress=not args.no_progress,
        limit=args.limit,
    )
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
