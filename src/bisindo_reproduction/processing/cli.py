"""Dataset processing CLI: reduce -> interpolate (optional) -> normalize."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .interpolation import interpolate_pose
from .normalization import normalize_pose
from .reduction import reduce_holistic
from ..pose_io import Pose


def _valid_processed_pose(path: Path) -> bool:
    try:
        pose = Pose.from_file(str(path))
        return (
            pose.header.total_points == 178
            and pose.body.data.ndim == 4
            and pose.body.data.shape[2] == 178
            and pose.body.confidence.shape == pose.body.data.shape[:3]
        )
    except Exception:  # noqa: BLE001 - invalid existing output is reprocessed
        return False


def process_one(
    input_path: str | Path,
    output_path: str | Path,
    *,
    interpolate: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Process one raw `.pose` and preserve its filename mapping."""

    source_path = Path(input_path)
    destination = Path(output_path)
    if destination.exists() and not force and _valid_processed_pose(destination):
        existing = Pose.from_file(str(destination))
        return {
            "input": str(source_path),
            "output": str(destination),
            "status": "skipped",
            "frames": int(existing.body.data.shape[0]),
            "fps": existing.body.fps,
            "input_landmarks": None,
            "output_landmarks": existing.header.total_points,
            "interpolate": interpolate,
        }

    source = Pose.from_file(str(source_path))
    reduced = reduce_holistic(source)
    staged = interpolate_pose(reduced) if interpolate else reduced
    normalized = normalize_pose(staged)
    destination.parent.mkdir(parents=True, exist_ok=True)
    normalized.write_file(str(destination))
    return {
        "input": str(source_path),
        "output": str(destination),
        "status": "success",
        "frames": int(normalized.body.data.shape[0]),
        "fps": normalized.body.fps,
        "input_landmarks": source.header.total_points,
        "output_landmarks": normalized.header.total_points,
        "interpolate": interpolate,
    }


def process_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    interpolate: bool = False,
    force: bool = False,
    log_path: str | Path | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    """Process sorted `.pose` files with resume and per-file failure logging."""

    source_dir = Path(input_dir)
    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(source_dir.glob("*.pose"))
    if log_path is None:
        log_path = Path("results/processing_log.jsonl")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    with log_path.open("w", encoding="utf-8") as log_stream:
        iterator = tqdm(paths, desc="Processing poses", unit="file", disable=not progress)
        for source_path in iterator:
            destination = destination_dir / f"{source_path.stem}.pose"
            try:
                record = process_one(
                    source_path,
                    destination,
                    interpolate=interpolate,
                    force=force,
                )
            except Exception as exc:  # noqa: BLE001 - isolate one bad file
                record = {
                    "input": str(source_path),
                    "output": str(destination),
                    "status": "failed",
                    "error": str(exc),
                    "interpolate": interpolate,
                }
            records.append(record)
            log_stream.write(json.dumps(record, sort_keys=True) + "\n")
            log_stream.flush()

    summary = {
        "input_dir": str(source_dir),
        "output_dir": str(destination_dir),
        "input_files": len(paths),
        "succeeded": sum(record["status"] == "success" for record in records),
        "skipped": sum(record["status"] == "skipped" for record in records),
        "failed": sum(record["status"] == "failed" for record in records),
        "total_output_frames": sum(record.get("frames", 0) for record in records),
        "interpolate": interpolate,
        "log": str(log_path),
        "failures": [record for record in records if record["status"] == "failed"],
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Process thesis .pose files")
    parser.add_argument("input_dir", type=str)
    parser.add_argument("output_dir", type=str)
    parser.add_argument("--interpolate", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log", type=str, default="results/processing_log.jsonl")
    parser.add_argument("--summary", type=str, default=None)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    summary = process_dataset(
        args.input_dir,
        args.output_dir,
        interpolate=args.interpolate,
        force=args.force,
        log_path=args.log,
        progress=not args.no_progress,
    )
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
