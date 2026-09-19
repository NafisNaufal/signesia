"""Single-file, directory, and paired evaluation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
from tqdm import tqdm

from ..pose_io import Pose
from .metrics import (
    acceleration_stats,
    completeness_rate,
    completeness_rate_per_component,
    temporal_consistency_loss,
    velocity_stats,
)


def evaluate_pose_file(pose_path: str | Path, theta: float = 0.5) -> dict[str, Any]:
    """Evaluate one `.pose`; return an error record instead of raising."""

    path = Path(pose_path)
    try:
        pose = Pose.from_file(str(path))
        confidence = pose.body.confidence
        confidence_2d = confidence[:, 0, :]
        data = np.ma.filled(pose.body.data[:, 0, :, :2], 0).astype(np.float64)
        frames, points, _dims = data.shape

        velocity = velocity_stats(data, confidence_2d, theta)
        acceleration = acceleration_stats(data, confidence_2d, theta)
        return {
            "file": path.name,
            "n_frames": frames,
            "fps": float(pose.body.fps),
            "n_landmarks": points,
            "completeness_rate": completeness_rate(confidence, theta),
            "cr_per_component": completeness_rate_per_component(pose, theta),
            "temporal_consistency_loss": temporal_consistency_loss(
                data, confidence_2d, theta
            ),
            "mean_velocity": velocity["mean"],
            "std_velocity": velocity["std"],
            "max_velocity": velocity["max"],
            "n_valid_velocity_pairs": velocity["n_valid_pairs"],
            "mean_acceleration": acceleration["mean"],
            "std_acceleration": acceleration["std"],
            "max_acceleration": acceleration["max"],
            "p95_acceleration": acceleration["p95"],
            "n_valid_acceleration_triples": acceleration["n_valid_triples"],
            "jitteriest_landmark_idx": acceleration["jitteriest_idx"],
        }
    except Exception as exc:  # noqa: BLE001 - thesis dataset loop isolates file errors
        return {"file": path.name, "error": str(exc)}


def evaluate_dataset(
    pose_dir: str | Path,
    theta: float = 0.5,
    *,
    desc: str = "Processing poses",
    progress: bool = True,
) -> list[dict[str, Any]]:
    paths = sorted(Path(pose_dir).glob("*.pose"))
    results: list[dict[str, Any]] = []
    failed: list[str] = []
    iterator: Iterable[Path] = tqdm(paths, desc=desc, unit="file", disable=not progress)
    for path in iterator:
        result = evaluate_pose_file(path, theta)
        if "error" in result:
            failed.append(result["file"])
        else:
            results.append(result)
    if failed:
        print(f"[{desc}] Skipped {len(failed)} file(s) due to read errors.")
    return results


_NUMERIC_COMPARISON_KEYS = [
    "n_frames",
    "fps",
    "n_landmarks",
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


def compare_results(
    original: list[dict[str, Any]],
    processed: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    orig_map = {Path(result["file"]).stem: result for result in original}
    proc_map = {Path(result["file"]).stem: result for result in processed}
    common = sorted(set(orig_map) & set(proc_map))
    unpaired_original = sorted(set(orig_map) - set(proc_map))
    unpaired_processed = sorted(set(proc_map) - set(orig_map))

    paired: list[dict[str, Any]] = []
    for stem in common:
        original_result = orig_map[stem]
        processed_result = proc_map[stem]
        row: dict[str, Any] = {"file": original_result["file"]}
        for key in _NUMERIC_COMPARISON_KEYS:
            original_value = original_result.get(key)
            processed_value = processed_result.get(key)
            row[f"orig_{key}"] = original_value
            row[f"proc_{key}"] = processed_value
            row[f"delta_{key}"] = (
                processed_value - original_value
                if original_value is not None and processed_value is not None
                else None
            )
        row["orig_jitteriest_landmark_idx"] = original_result.get("jitteriest_landmark_idx")
        row["proc_jitteriest_landmark_idx"] = processed_result.get("jitteriest_landmark_idx")
        delta_cr = row["delta_completeness_rate"]
        delta_ltc = row["delta_temporal_consistency_loss"]
        row["cr_improved"] = bool(delta_cr > 0) if delta_cr is not None else None
        row["ltc_improved"] = bool(delta_ltc < 0) if delta_ltc is not None else None
        paired.append(row)
    return paired, unpaired_original, unpaired_processed
