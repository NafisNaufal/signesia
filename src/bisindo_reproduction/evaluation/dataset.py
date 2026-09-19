"""Dataset-level paired evaluation and CSV/JSON report generation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from tqdm import tqdm

from .evaluate import compare_results, evaluate_pose_file


def _evaluate_dir(path: Path, theta: float, progress: bool, desc: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    successful: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    paths = sorted(path.glob("*.pose"))
    iterator = tqdm(paths, desc=desc, unit="file", disable=not progress)
    for pose_path in iterator:
        result = evaluate_pose_file(pose_path, theta)
        (failed if "error" in result else successful).append(result)
    return successful, failed


def _safe_component_key(component: str) -> str:
    return component.lower().replace(" ", "_")


def paired_rows(original: list[dict[str, Any]], processed: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    rows, unpaired_original, unpaired_processed = compare_results(original, processed)
    original_map = {Path(result["file"]).stem: result for result in original}
    processed_map = {Path(result["file"]).stem: result for result in processed}
    for row in rows:
        stem = Path(row["file"]).stem
        original_cr = original_map[stem].get("cr_per_component", {})
        processed_cr = processed_map[stem].get("cr_per_component", {})
        for component in sorted(set(original_cr) | set(processed_cr)):
            key = _safe_component_key(component)
            original_value = original_cr.get(component)
            processed_value = processed_cr.get(component)
            row[f"orig_cr_{key}"] = original_value
            row[f"proc_cr_{key}"] = processed_value
            row[f"delta_cr_{key}"] = (
                processed_value - original_value
                if original_value is not None and processed_value is not None
                else None
            )
    return rows, unpaired_original, unpaired_processed


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = sorted({key for row in rows for key in row})
    keys.remove("file")
    keys.insert(0, "file")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _summary_metric(rows: list[dict[str, Any]], key: str) -> dict[str, float | None]:
    original_values = [row[f"orig_{key}"] for row in rows if row.get(f"orig_{key}") is not None]
    processed_values = [row[f"proc_{key}"] for row in rows if row.get(f"proc_{key}") is not None]

    def stats(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"mean": None, "std": None}
        return {"mean": float(mean(values)), "std": float(stdev(values)) if len(values) > 1 else 0.0}

    original_stats = stats(original_values)
    processed_stats = stats(processed_values)
    delta = (
        processed_stats["mean"] - original_stats["mean"]
        if processed_stats["mean"] is not None and original_stats["mean"] is not None
        else None
    )
    return {"original": original_stats, "processed": processed_stats, "delta_mean": delta}


def _summary_component_cr(rows: list[dict[str, Any]], component_key: str) -> dict[str, float | None]:
    return _summary_metric(rows, f"cr_{component_key}")


def evaluate_paired_dataset(
    original_dir: str | Path,
    processed_dir: str | Path,
    output_dir: str | Path,
    *,
    theta: float = 0.5,
    progress: bool = True,
) -> dict[str, Any]:
    original, original_failures = _evaluate_dir(Path(original_dir), theta, progress, "Evaluating original")
    processed, processed_failures = _evaluate_dir(Path(processed_dir), theta, progress, "Evaluating processed")
    rows, unpaired_original, unpaired_processed = paired_rows(original, processed)

    output = Path(output_dir)
    per_file_path = output / "per_file.csv"
    summary_path = output / "summary.json"
    _write_csv(per_file_path, rows)

    metric_keys = [
        "completeness_rate",
        "temporal_consistency_loss",
        "mean_velocity",
        "std_velocity",
        "max_velocity",
        "mean_acceleration",
        "std_acceleration",
        "max_acceleration",
        "p95_acceleration",
    ]
    cr_improved = sum(row.get("cr_improved") is True for row in rows)
    ltc_improved = sum(row.get("ltc_improved") is True for row in rows)
    component_keys = sorted(
        {
            key.removeprefix("orig_cr_")
            for row in rows
            for key in row
            if key.startswith("orig_cr_")
        }
    )
    summary: dict[str, Any] = {
        "theta": theta,
        "original_dir": str(original_dir),
        "processed_dir": str(processed_dir),
        "original_files": len(original),
        "processed_files": len(processed),
        "paired_files": len(rows),
        "unpaired_original": unpaired_original,
        "unpaired_processed": unpaired_processed,
        "original_failures": original_failures,
        "processed_failures": processed_failures,
        "cr_improved_files": cr_improved,
        "cr_decreased_or_unchanged_files": len(rows) - cr_improved,
        "ltc_improved_files": ltc_improved,
        "metrics": {key: _summary_metric(rows, key) for key in metric_keys},
        "cr_per_component": {
            key: _summary_component_cr(rows, key) for key in component_keys
        },
        "outputs": {"per_file_csv": str(per_file_path), "summary_json": str(summary_path)},
    }
    output.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate paired original and processed BISINDO pose datasets")
    parser.add_argument("--original", required=True)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    summary = evaluate_paired_dataset(
        args.original,
        args.processed,
        args.output_dir,
        theta=args.theta,
        progress=not args.no_progress,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
