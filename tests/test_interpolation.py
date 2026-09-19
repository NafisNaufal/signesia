import numpy as np
import pytest
from scipy.interpolate import interp1d

from bisindo_reproduction.pose_io import PoseBody
from bisindo_reproduction.processing.interpolation import interpolate_body


def _body(values, confidence):
    values = np.asarray(values, dtype=np.float32)
    data = values.reshape(len(values), 1, 1, 1)
    conf = np.asarray(confidence, dtype=np.float32).reshape(len(values), 1, 1)
    return PoseBody(10.0, data, conf)


def _interpolated_expected(values, confidence, kind="cubic"):
    values = np.asarray(values, dtype=np.float64)
    confidence = np.asarray(confidence, dtype=np.float64)
    steps = np.linspace(0, 1, len(values))
    valid = confidence != 0
    partial_steps = steps[valid]
    partial_values = values[valid]
    if len(partial_steps) == 0:
        return np.zeros(len(values)), np.zeros(len(values))
    if len(partial_steps) == 1:
        function = lambda target: np.repeat(
            np.array([[partial_values[0], 1.0]]), len(target), axis=0
        )
    else:
        this_kind = kind if len(partial_steps) > 3 else "quadratic" if len(partial_steps) > 2 and kind == "cubic" else "linear"
        function = interp1d(
            partial_steps,
            np.column_stack([partial_values, np.ones(len(partial_values))]),
            axis=0,
            kind=this_kind,
        )
    new_steps = steps
    if partial_steps[0] == 0 and partial_steps[-1] == 1:
        result = np.asarray(function(new_steps))
    else:
        result = np.zeros((len(new_steps), 2))
        first = np.argwhere(new_steps >= partial_steps[0])
        first_index = first[0][0] if len(first) else 0
        last = np.argwhere(new_steps > partial_steps[-1])
        last_index = last[0][0] if len(last) else len(new_steps)
        if first_index != last_index:
            result[first_index:last_index] = function(new_steps[first_index:last_index])
    return result[:, 0], result[:, 1]


def test_no_missing_values_are_unchanged():
    body = _body([0, 1, 4, 9, 16], [1, 1, 1, 1, 1])
    result = interpolate_body(body)
    np.testing.assert_allclose(result.data.data[:, 0, 0, 0], [0, 1, 4, 9, 16])
    np.testing.assert_allclose(result.confidence[:, 0, 0], 1)


def test_internal_single_and_consecutive_missing_values_use_cubic():
    values = [0, 1, 2, 3, 4, 5]
    for confidence in ([1, 0, 1, 1, 1, 1], [1, 0, 0, 1, 1, 1]):
        body = _body(values, confidence)
        result = interpolate_body(body)
        expected_values, expected_confidence = _interpolated_expected(values, confidence)
        np.testing.assert_allclose(result.data.data[:, 0, 0, 0], expected_values, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(result.confidence[:, 0, 0], expected_confidence, rtol=1e-5, atol=1e-5)


def test_boundary_missing_values_remain_zero_without_extrapolation():
    values = [100, 0, 4, 9, 16, 0]
    confidence = [0, 1, 1, 1, 1, 0]
    result = interpolate_body(_body(values, confidence))
    assert result.data.data[0, 0, 0, 0] == 0
    assert result.data.data[-1, 0, 0, 0] == 0
    assert result.confidence[0, 0, 0] == 0
    assert result.confidence[-1, 0, 0] == 0
    np.testing.assert_allclose(result.data.data[1:5, 0, 0, 0], values[1:5])


@pytest.mark.parametrize(
    ("confidence", "expected_kind"),
    [([1, 0, 1, 0, 1], "quadratic"), ([1, 0, 0, 1, 0], "linear")],
)
def test_three_and_two_valid_observations_fallback(confidence, expected_kind):
    values = [0, 5, 10, 15, 20]
    result = interpolate_body(_body(values, confidence))
    expected, _ = _interpolated_expected(values, confidence)
    np.testing.assert_allclose(result.data.data[:, 0, 0, 0], expected)


def test_one_valid_observation_is_kept_only_at_its_observed_time():
    result = interpolate_body(_body([0, 0, 7, 0, 0], [0, 0, 1, 0, 0]))
    np.testing.assert_allclose(result.data.data[:, 0, 0, 0], [0, 0, 7, 0, 0])
    np.testing.assert_allclose(result.confidence[:, 0, 0], [0, 0, 1, 0, 0])


def test_zero_valid_observations_are_all_zero():
    result = interpolate_body(_body([3, 4, 5, 6], [0, 0, 0, 0]))
    np.testing.assert_allclose(result.data.data[:, 0, 0, 0], 0)
    np.testing.assert_allclose(result.confidence[:, 0, 0], 0)


def test_single_frame_is_rejected_by_thesis_implementation():
    with pytest.raises(ValueError, match="single frame"):
        interpolate_body(_body([1], [1]))
