"""Render a thesis-reference comparison without changing any algorithm."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


THESIS_TARGETS = {
    "completeness_rate": (0.9568, 0.9779),
    "temporal_consistency_loss": (267.9, 0.003028),
    "mean_velocity": (5.8659, 0.0198),
    "mean_acceleration": (4.3794, 0.0152),
    "p95_acceleration": (14.2037, 0.0715),
}

THESIS_COMPONENT_CR_TARGETS = {
    "pose_landmark": (0.6948, 0.7537),
    "face_landmarks": (0.9978, 0.9999),
    "left_hand_landmarks": (0.8790, 0.9346),
    "right_hand_landmarks": (0.9438, 0.9726),
    "pose_world_landmarks": (0.6948, None),
}


def _format(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.8g}"


def _difference(actual: float | None, expected: float | None) -> tuple[str, str]:
    if actual is None or expected is None:
        return "n/a", "n/a"
    absolute = abs(actual - expected)
    relative = absolute / abs(expected) if expected else None
    return _format(absolute), _format(relative)


def render(summary: dict) -> str:
    lines = [
        "# Reproduction Differences",
        "",
        "This report compares measured dataset means with the numerical values",
        "reported in docs/Skripsi.pdf. It is diagnostic only; no algorithm or",
        "parameter is changed to reduce these differences.",
        "",
        f"- Paired files evaluated: {summary.get('paired_files', 0)}",
        f"- Theta: {summary.get('theta')}",
        f"- Original evaluation failures: {len(summary.get('original_failures', []))}",
        f"- Processed evaluation failures: {len(summary.get('processed_failures', []))}",
        "",
        "## Reported aggregate metrics",
        "",
        "| Metric | Thesis original | Reproduced original | Abs. diff | Rel. diff | Thesis processed | Reproduced processed | Abs. diff | Rel. diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    metrics = summary.get("metrics", {})
    for key, (expected_original, expected_processed) in THESIS_TARGETS.items():
        actual = metrics.get(key, {})
        actual_original = actual.get("original", {}).get("mean")
        actual_processed = actual.get("processed", {}).get("mean")
        original_abs, original_rel = _difference(actual_original, expected_original)
        processed_abs, processed_rel = _difference(actual_processed, expected_processed)
        lines.append(
            f"| {key} | {_format(expected_original)} | {_format(actual_original)} | "
            f"{original_abs} | {original_rel} | {_format(expected_processed)} | "
            f"{_format(actual_processed)} | {processed_abs} | {processed_rel} |"
        )
    lines.extend(
        [
            "",
            "## Completeness by component",
            "",
            "| Component | Thesis original | Reproduced original | Abs. diff | Rel. diff | Thesis processed | Reproduced processed | Abs. diff | Rel. diff |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    component_metrics = summary.get("cr_per_component", {})
    for key, (expected_original, expected_processed) in THESIS_COMPONENT_CR_TARGETS.items():
        actual = component_metrics.get(key, {})
        actual_original = actual.get("original", {}).get("mean")
        actual_processed = actual.get("processed", {}).get("mean")
        original_abs, original_rel = _difference(actual_original, expected_original)
        processed_abs, processed_rel = _difference(actual_processed, expected_processed)
        lines.append(
            f"| {key} | {_format(expected_original)} | {_format(actual_original)} | "
            f"{original_abs} | {original_rel} | {_format(expected_processed)} | "
            f"{_format(actual_processed)} | {processed_abs} | {processed_rel} |"
        )
    lines.extend(
        [
            "",
            "## Thesis dataset-count references",
            "",
            "| Quantity | Thesis reference | Reproduced |",
            "|---|---:|---:|",
            f"| Input videos | 1,033 | {summary.get('original_files', 0) + len(summary.get('original_failures', []))} |",
            f"| Paired files | 1,033 | {summary.get('paired_files', 0)} |",
            f"| CR improved | 952 | {summary.get('cr_improved_files', 0)} |",
            f"| CR decreased/unchanged | 81 | {summary.get('cr_decreased_or_unchanged_files', 0)} |",
            "",
            "## Plausible discrepancy sources",
            "",
            "- The thesis may have used a different video edit, codec decode, or",
            "  dataset snapshot even though the workspace contains 1,033 files.",
            "- MediaPipe 0.10.21 behavior can vary through the installed",
            "  platform/runtime delegate and OpenCV video decoding path.",
            "- The thesis contains implementation ambiguities recorded in",
            "  REPRODUCTION_NOTES.md, including the 128-vs-110 face wording and",
            "  pose-world coordinate description.",
            "- Reported thesis values are rounded aggregate references; this",
            "  reproduction computes directly from per-file float data.",
            "",
            "Any discrepancy should be investigated from input coverage, media",
            "decoding, dependency behavior, or thesis implementation ambiguity;",
            "it must not be corrected by tuning toward the reference values.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/summary.json", type=Path)
    parser.add_argument("--output", default="REPRODUCTION_DIFFERENCES.md", type=Path)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    args.output.write_text(render(summary))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
