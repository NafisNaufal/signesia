"""Thesis evaluation metrics, reproduced from Skripsi.pdf pp. 104-111."""

from __future__ import annotations

from typing import Any

import numpy as np


def completeness_rate(confidence: np.ndarray, theta: float = 0.5) -> float:
    """Compute mean detected-landmark proportion for person zero."""

    confidence = np.asarray(confidence)
    if confidence.ndim != 3:
        raise ValueError(f"Confidence must have shape (T, P, N), got {confidence.shape}")
    frames, _people, points = confidence.shape
    if frames == 0 or points == 0:
        return 0.0
    detected = (confidence[:, 0, :] > theta).sum(axis=1)
    return float(detected.mean() / points)


def completeness_rate_per_component(pose: Any, theta: float = 0.5) -> dict[str, float]:
    confidence = pose.body.confidence
    result = {"overall": completeness_rate(confidence, theta)}
    start = 0
    for component in pose.header.components:
        points = len(component.points)
        result[component.name] = completeness_rate(
            confidence[:, :, start : start + points], theta
        )
        start += points
    return result


def temporal_consistency_loss(
    data: np.ndarray,
    confidence: np.ndarray,
    theta: float = 0.5,
) -> float:
    """Mean squared coordinate displacement over valid adjacent pairs."""

    data = np.asarray(data)
    confidence = np.asarray(confidence)
    frames = data.shape[0]
    if frames < 2:
        return 0.0
    detected = confidence > theta
    valid_pair = detected[:-1] & detected[1:]
    n_valid = int(valid_pair.sum())
    if n_valid == 0:
        return 0.0
    diff = data[1:] - data[:-1]
    squared_norms = (diff**2).sum(axis=-1)
    return float(squared_norms[valid_pair].sum() / n_valid)


def _empty_velocity(points: int) -> dict[str, Any]:
    return {
        "mean": 0.0,
        "std": 0.0,
        "max": 0.0,
        "per_landmark_mean": [0.0] * points,
        "n_valid_pairs": 0,
    }


def velocity_stats(
    data: np.ndarray,
    confidence: np.ndarray,
    theta: float = 0.5,
) -> dict[str, Any]:
    """Return first-order displacement statistics over valid adjacent pairs."""

    data = np.asarray(data)
    confidence = np.asarray(confidence)
    frames, points, _dims = data.shape
    empty = _empty_velocity(points)
    if frames < 2:
        return empty
    detected = confidence > theta
    valid_pair = detected[:-1] & detected[1:]
    n_valid = int(valid_pair.sum())
    if n_valid == 0:
        return empty
    diff = data[1:] - data[:-1]
    magnitude = np.sqrt((diff**2).sum(axis=-1))
    magnitude_masked = np.ma.array(magnitude, mask=~valid_pair)
    per_landmark = magnitude_masked.mean(axis=0)
    return {
        "mean": float(magnitude_masked.mean()),
        "std": float(magnitude_masked.std()),
        "max": float(magnitude_masked.max()),
        "per_landmark_mean": np.ma.filled(per_landmark, 0.0).tolist(),
        "n_valid_pairs": n_valid,
    }


def _empty_acceleration(points: int) -> dict[str, Any]:
    return {
        "mean": 0.0,
        "std": 0.0,
        "max": 0.0,
        "p95": 0.0,
        "per_landmark_mean": [0.0] * points,
        "jitteriest_idx": 0,
        "n_valid_triples": 0,
    }


def acceleration_stats(
    data: np.ndarray,
    confidence: np.ndarray,
    theta: float = 0.5,
) -> dict[str, Any]:
    """Return second-order displacement/jitter statistics."""

    data = np.asarray(data)
    confidence = np.asarray(confidence)
    frames, points, _dims = data.shape
    empty = _empty_acceleration(points)
    if frames < 3:
        return empty
    detected = confidence > theta
    valid_triple = detected[:-2] & detected[1:-1] & detected[2:]
    n_valid = int(valid_triple.sum())
    if n_valid == 0:
        return empty
    acceleration = data[2:] - 2.0 * data[1:-1] + data[:-2]
    magnitude = np.sqrt((acceleration**2).sum(axis=-1))
    magnitude_masked = np.ma.array(magnitude, mask=~valid_triple)
    per_landmark = magnitude_masked.mean(axis=0)
    per_landmark_filled = np.ma.filled(per_landmark, 0.0)
    magnitude_valid = magnitude[valid_triple]
    return {
        "mean": float(magnitude_masked.mean()),
        "std": float(magnitude_masked.std()),
        "max": float(magnitude_masked.max()),
        "p95": float(np.percentile(magnitude_valid, 95)),
        "per_landmark_mean": per_landmark_filled.tolist(),
        "jitteriest_idx": int(np.argmax(per_landmark_filled)),
        "n_valid_triples": n_valid,
    }
