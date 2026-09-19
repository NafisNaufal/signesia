import numpy as np
import pytest

from bisindo_reproduction.extraction.holistic import raw_holistic_header
from bisindo_reproduction.pose_io import Pose, PoseBody
from bisindo_reproduction.processing.reduction import reduce_holistic
from bisindo_reproduction.processing.normalization import normalize_pose, normalization_parameters


def _reduced_pose_with_shoulders():
    raw_header = raw_holistic_header(100, 100)
    raw_data = np.zeros((2, 1, 576, 3), dtype=np.float32)
    raw_confidence = np.ones((2, 1, 576), dtype=np.float32)

    # Reduced point 0 is LEFT_SHOULDER (raw 11); point 1 is RIGHT_SHOULDER
    # (raw 12). The midpoint changes by frame so the test distinguishes one
    # global center from a per-frame center.
    raw_data[0, 0, 11] = [0.1, 0.0, 0.0]
    raw_data[0, 0, 12] = [0.3, 0.0, 0.0]
    raw_data[0, 0, 13] = [0.2, 0.2, 0.0]
    raw_data[1, 0, 11] = [0.2, 0.0, 0.0]
    raw_data[1, 0, 12] = [0.4, 0.0, 0.0]
    raw_data[1, 0, 13] = [0.3, 0.2, 0.0]
    return reduce_holistic(Pose(raw_header, PoseBody(30.0, raw_data, raw_confidence)))


def test_normalization_uses_global_center_and_mean_shoulder_width():
    pose = _reduced_pose_with_shoulders()
    parameters = normalization_parameters(pose)
    assert parameters["right_shoulder_index"] == 1
    assert parameters["left_shoulder_index"] == 0
    np.testing.assert_allclose(parameters["center"], [0.25, 0.0, 0.0])
    assert parameters["mean_shoulder_distance"] == pytest.approx(0.2)
    assert parameters["scale"] == pytest.approx(5.0)

    normalize_pose(pose)

    np.testing.assert_allclose(pose.body.data.data[0, 0, 0], [-0.75, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pose.body.data.data[0, 0, 1], [0.25, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pose.body.data.data[0, 0, 2], [-0.25, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pose.body.data.data[1, 0, 0], [-0.25, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pose.body.data.data[1, 0, 1], [0.75, 0.0, 0.0], atol=1e-6)


def test_normalization_preserves_confidence_and_masking():
    pose = _reduced_pose_with_shoulders()
    pose.body.confidence[0, 0, 2] = 0
    pose.body.data.mask[0, 0, 2, :] = True
    before_mask = pose.body.mask.copy()
    normalize_pose(pose)
    np.testing.assert_array_equal(pose.body.mask, before_mask)
    assert pose.body.confidence[0, 0, 2] == 0
