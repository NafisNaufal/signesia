"""CLI for interpolation-only validation."""

from __future__ import annotations

import argparse
import json

from .interpolation import interpolate_pose_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interpolate missing landmarks in a .pose file")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--new-fps", type=float, default=None)
    parser.add_argument("--kind", choices=["linear", "quadratic", "cubic"], default="cubic")
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    report = interpolate_pose_file(
        args.input,
        args.output,
        new_fps=args.new_fps,
        kind=args.kind,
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
