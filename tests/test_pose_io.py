"""Binary `.pose` contract tests for the raw stage."""

import numpy as np
import pytest

from bisindo_reproduction.extraction.holistic import raw_holistic_header
from bisindo_reproduction.pose_io import Pose, PoseBody


def test_raw_header_has_thesis_order_and_576_points():
    header = raw_holistic_header(1920, 1080)
    assert [component.name for component in header.components] == [
        "POSE_LANDMARK",
        "FACE_LANDMARKS",
        "LEFT_HAND_LANDMARKS",
        "RIGHT_HAND_LANDMARKS",
        "POSE_WORLD_LANDMARKS",
    ]
    assert [len(component.points) for component in header.components] == [33, 468, 21, 21, 33]
    assert header.total_points == 576
    assert header.num_dims == 3
    assert (header.dimensions.width, header.dimensions.height, header.dimensions.depth) == (1920, 1080, 0)


def test_pose_v02_round_trip_preserves_shape_and_confidence():
    header = raw_holistic_header(8, 6)
    data = np.arange(2 * 1 * 576 * 3, dtype=np.float32).reshape(2, 1, 576, 3)
    confidence = np.ones((2, 1, 576), dtype=np.float32)
    confidence[1, 0, 20] = 0.0
    pose = Pose(header, PoseBody(30.0, data, confidence))

    restored = Pose.read(pose.to_bytes())
    assert restored.header.version == pytest.approx(0.2)
    assert restored.body.data.shape == (2, 1, 576, 3)
    assert restored.body.confidence.shape == (2, 1, 576)
    np.testing.assert_allclose(restored.body.data.data, data)
    np.testing.assert_allclose(restored.body.confidence, confidence)
    assert bool(restored.body.mask[1, 0, 20, 0])
    assert not bool(restored.body.mask[0, 0, 20, 0])
