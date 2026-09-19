"""CLI for the reduction-only validation stage."""

from __future__ import annotations

import argparse
import json

from .reduction import reduce_pose_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reduce raw 576-point .pose to the thesis's 178-point layout")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    report = reduce_pose_file(args.input, args.output)
    if args.report:
        from pathlib import Path

        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
