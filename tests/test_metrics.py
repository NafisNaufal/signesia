import numpy as np

from bisindo_reproduction.evaluation.metrics import (
    acceleration_stats,
    completeness_rate,
    temporal_consistency_loss,
    velocity_stats,
)


def test_completeness_rate_uses_strict_threshold_and_person_zero():
    confidence = np.array(
        [
            [[0.6, 0.5, 0.4], [1.0, 1.0, 1.0]],
            [[1.0, 0.8, 0.0], [0.0, 0.0, 0.0]],
        ]
    )
    assert completeness_rate(confidence) == (1 / 3 + 2 / 3) / 2


def test_temporal_consistency_loss_uses_only_valid_adjacent_pairs():
    data = np.array(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 2.0]],
            [[3.0, 0.0], [0.0, 4.0]],
        ]
    )
    confidence = np.ones((3, 2))
    assert temporal_consistency_loss(data, confidence) == 13 / 4

    confidence[1, 1] = 0
    # Valid pairs: point 0 contributes 1 and 4; point 1 contributes none.
    assert temporal_consistency_loss(data, confidence) == 5 / 2


def test_velocity_stats_returns_masked_aggregates_and_per_landmark_values():
    data = np.array(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[3.0, 4.0], [0.0, 1.0]],
            [[3.0, 4.0], [0.0, 3.0]],
        ]
    )
    confidence = np.ones((3, 2))
    result = velocity_stats(data, confidence)
    np.testing.assert_allclose(result["mean"], (5 + 1 + 0 + 2) / 4)
    np.testing.assert_allclose(result["std"], np.std([5, 1, 0, 2]))
    assert result["max"] == 5
    np.testing.assert_allclose(result["per_landmark_mean"], [2.5, 1.5])
    assert result["n_valid_pairs"] == 4


def test_acceleration_stats_returns_p95_and_jitteriest_landmark():
    data = np.array(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[3.0, 0.0], [0.0, 5.0]],
            [[6.0, 0.0], [0.0, 12.0]],
        ]
    )
    confidence = np.ones((4, 2))
    result = acceleration_stats(data, confidence)
    # Point 0 second differences are 1,1; point 1 are 3,3.
    np.testing.assert_allclose(result["mean"], 2.0)
    np.testing.assert_allclose(result["per_landmark_mean"], [1.0, 3.0])
    assert result["jitteriest_idx"] == 1
    assert result["n_valid_triples"] == 4
    np.testing.assert_allclose(result["p95"], 3.0)


def test_empty_metric_cases_return_thesis_defaults():
    data = np.zeros((3, 2, 2))
    confidence = np.zeros((3, 2))
    assert temporal_consistency_loss(data[:1], confidence[:1]) == 0.0
    velocity = velocity_stats(data[:1], confidence[:1])
    assert velocity == {
        "mean": 0.0,
        "std": 0.0,
        "max": 0.0,
        "per_landmark_mean": [0.0, 0.0],
        "n_valid_pairs": 0,
    }
    acceleration = acceleration_stats(data, confidence)
    assert acceleration["mean"] == 0.0
    assert acceleration["n_valid_triples"] == 0
