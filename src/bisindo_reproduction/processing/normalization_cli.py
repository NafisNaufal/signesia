"""CLI for shoulder normalization-only validation."""

from __future__ import annotations

import argparse
import json

from .normalization import normalize_pose_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Normalize a reduced .pose file by mean shoulder width")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--scale-factor", type=float, default=1.0)
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    report = normalize_pose_file(
        args.input,
        args.output,
        scale_factor=args.scale_factor,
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
