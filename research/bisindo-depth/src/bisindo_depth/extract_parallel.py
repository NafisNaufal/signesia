"""Parallel, resumable raw extraction with the reproduction's MediaPipe 0.10.21 pipeline.

Every video is extracted by ``bisindo_reproduction.extraction.holistic.extract_video_to_file``
(576 raw landmarks, thesis-compatible Holistic config), so the BISINDO dictionary,
WL-BISINDO, and the ASL subset share one extractor. Output paths mirror the input tree
with a ``.pose`` suffix; valid outputs are skipped and failures are logged, never repaired.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm


def _valid_existing(path: Path) -> bool:
    """Loads, has 576 points and >= 1 frame.

    Unlike the reproduction runner, the frame count is not compared with OpenCV's
    CAP_PROP_FRAME_COUNT: for variable-frame-rate phone videos (e.g. WL-BISINDO) that
    header value overstates the number of decodable frames, which would force
    re-extraction on every resume. The mismatch is logged at extraction time instead.
    """

    from bisindo_reproduction.extraction.holistic import RAW_LANDMARK_COUNT
    from bisindo_reproduction.pose_io import Pose

    try:
        pose = Pose.from_file(str(path))
        return pose.header.total_points == RAW_LANDMARK_COUNT and pose.body.data.shape[0] > 0
    except Exception:  # noqa: BLE001 - unreadable output is re-extracted
        return False


def _work(video: str, output: str, force: bool) -> dict[str, Any]:
    # Imported inside the worker so each process initialises MediaPipe on its own.
    import cv2

    from bisindo_reproduction.extraction.holistic import extract_video_to_file

    video_path, output_path = Path(video), Path(output)
    try:
        if output_path.exists() and not force and _valid_existing(output_path):
            return {"input": video, "output": output, "status": "skipped"}
        cap = cv2.VideoCapture(video)
        header_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        record = extract_video_to_file(video_path, output_path, progress=False)
        record["header_frames"] = header_frames
        record["status"] = "success"
        return record
    except Exception as exc:  # noqa: BLE001 - isolate one bad file
        return {"input": video, "output": output, "status": "failed", "error": str(exc)}


def list_videos(input_dir: Path, pattern: str) -> list[Path]:
    return sorted(input_dir.rglob(pattern))


def extract_parallel(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    workers: int,
    pattern: str = "*.mp4",
    log_path: str | Path,
    force: bool = False,
    limit: int | None = None,
    video_list: str | Path | None = None,
) -> dict[str, Any]:
    source, destination = Path(input_dir), Path(output_dir)
    if video_list:  # explicit subset: one path per line, relative to input_dir
        names = [l.strip() for l in Path(video_list).read_text().splitlines() if l.strip()]
        videos = sorted(source / n for n in names)
    else:
        videos = list_videos(source, pattern)
    if limit is not None:
        videos = videos[:limit]
    jobs = [(str(v), str((destination / v.relative_to(source)).with_suffix(".pose"))) for v in videos]

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    with log_path.open("w", encoding="utf-8") as log, ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_work, video, output, force) for video, output in jobs]
        for future in tqdm(as_completed(futures), total=len(futures), desc="extract", unit="file"):
            record = future.result()
            records.append(record)
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()

    done = [r for r in records if r["status"] == "success"]
    missing: Counter[str] = Counter()
    for record in done:
        missing.update(record.get("missing_components", {}))
    return {
        "input_dir": str(source),
        "output_dir": str(destination),
        "input_files": len(jobs),
        "succeeded": len(done),
        "skipped": sum(r["status"] == "skipped" for r in records),
        "failed": sum(r["status"] == "failed" for r in records),
        "frames_extracted": sum(r.get("frames", 0) for r in done),
        "header_frame_mismatches": sum(r.get("header_frames", r.get("frames")) != r.get("frames") for r in done),
        "missing_component_frames": dict(missing),
        "failures": sorted((r for r in records if r["status"] == "failed"), key=lambda r: r["input"]),
        "log": str(log_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--pattern", default="*.mp4")
    parser.add_argument("--log", required=True)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--list", dest="video_list", default=None, help="file of video paths relative to input_dir")
    args = parser.parse_args(argv)
    summary = extract_parallel(
        args.input_dir,
        args.output_dir,
        workers=args.workers,
        pattern=args.pattern,
        log_path=args.log,
        force=args.force,
        limit=args.limit,
        video_list=args.video_list,
    )
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2, sort_keys=True))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
