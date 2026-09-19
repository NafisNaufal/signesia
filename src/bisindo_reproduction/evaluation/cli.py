"""Thesis-compatible evaluation command line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import compare_results, evaluate_dataset, evaluate_pose_file


def _write_json(output: str | Path, value: object) -> None:
    path = Path(output)
    if path.suffix.lower() != ".json":
        path.mkdir(parents=True, exist_ok=True)
        path = path / "evaluation.json"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate BISINDO .pose files")
    parser.add_argument("--file", type=str)
    parser.add_argument("--dir", type=str)
    parser.add_argument("--original", type=str)
    parser.add_argument("--processed", type=str)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--theta", type=float, default=0.5)
    args = parser.parse_args(argv)

    if args.file:
        result = evaluate_pose_file(args.file, args.theta)
        if args.output:
            _write_json(args.output, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 1 if "error" in result else 0

    if args.original and args.processed:
        if not args.output:
            parser.error("--output is required for comparison mode")
        original = evaluate_dataset(args.original, args.theta, desc="Processing original")
        processed = evaluate_dataset(args.processed, args.theta, desc="Processing processed")
        paired, unpaired_original, unpaired_processed = compare_results(original, processed)
        result = {
            "original": original,
            "processed": processed,
            "paired": paired,
            "unpaired_original": unpaired_original,
            "unpaired_processed": unpaired_processed,
        }
        _write_json(args.output, result)
        print(json.dumps({"paired": len(paired), "unpaired_original": len(unpaired_original), "unpaired_processed": len(unpaired_processed)}, indent=2))
        return 0

    if args.dir:
        result = evaluate_dataset(args.dir, args.theta)
        if args.output:
            _write_json(args.output, result)
        else:
            print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
