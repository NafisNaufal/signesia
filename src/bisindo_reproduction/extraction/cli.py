"""Command-line entry point matching Tabel 5.1-5.3."""

from __future__ import annotations

import argparse
import json

from .holistic import extract_video_to_file, parse_additional_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract MediaPipe Holistic landmarks to a .pose file")
    parser.add_argument("-i", required=True, type=str, help="path to input video file")
    parser.add_argument("-o", required=True, type=str, help="path to output pose file")
    parser.add_argument("--format", choices=["mediapipe"], default="mediapipe", type=str)
    parser.add_argument("--additional-config", type=str, default=None)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        help="optional JSON path for the extraction report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.format != "mediapipe":
        raise NotImplementedError("Pose format not supported")
    report = extract_video_to_file(
        args.i,
        args.o,
        additional_holistic_config=parse_additional_config(args.additional_config),
        progress=not args.no_progress,
    )
    if args.report:
        from pathlib import Path

        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
