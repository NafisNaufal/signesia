import numpy as np

from bisindo_reproduction.extraction.holistic import raw_holistic_header
from bisindo_reproduction.pose_io import Pose, PoseBody
from bisindo_reproduction.processing.reduction import (
    FACE_CONTOUR_INDICES,
    REDUCED_COMPONENT_NAMES,
    REDUCED_LANDMARK_COUNTS,
    REDUCED_LANDMARK_COUNT,
    reduce_holistic,
    reduction_mapping,
)


def _encoded_raw_pose():
    header = raw_holistic_header(1920, 1080)
    points = header.total_points
    data = np.zeros((2, 1, points, 3), dtype=np.float32)
    for index in range(points):
        data[:, 0, index, :] = index
    confidence = np.ones((2, 1, points), dtype=np.float32)
    confidence[1, 0, 15] = 0
    return Pose(header, PoseBody(30.0, data, confidence))


def test_frozen_face_mapping_has_128_unique_indices():
    assert len(FACE_CONTOUR_INDICES) == 128
    assert len(set(FACE_CONTOUR_INDICES)) == 128
    assert min(FACE_CONTOUR_INDICES) >= 0
    assert max(FACE_CONTOUR_INDICES) < 468


def test_reduction_produces_exact_order_and_component_sizes():
    pose = _encoded_raw_pose()
    names, indices, components = reduction_mapping(pose.header)

    assert len(names) == REDUCED_LANDMARK_COUNT == 178
    assert indices[:8] == [11, 12, 13, 14, 15, 16, 23, 24]
    assert indices[8:136] == [33 + index for index in FACE_CONTOUR_INDICES]
    assert indices[136:157] == list(range(501, 522))
    assert indices[157:] == list(range(522, 543))
    assert [component.name for component in components] == list(REDUCED_COMPONENT_NAMES)
    assert [len(component.points) for component in components] == list(REDUCED_LANDMARK_COUNTS)


def test_reduction_preserves_values_confidence_and_drops_world_points():
    pose = _encoded_raw_pose()
    reduced = reduce_holistic(pose)

    assert reduced.body.data.shape == (2, 1, 178, 3)
    assert reduced.body.confidence.shape == (2, 1, 178)
    np.testing.assert_allclose(reduced.body.data[0, 0, 0], [11, 11, 11])
    np.testing.assert_allclose(reduced.body.data[0, 0, 8], [33, 33, 33])
    np.testing.assert_allclose(reduced.body.data[0, 0, 136], [501, 501, 501])
    np.testing.assert_allclose(reduced.body.data[0, 0, 157], [522, 522, 522])
    assert reduced.body.confidence[1, 0, 4] == 0
    assert "POSE_WORLD_LANDMARKS" not in [component.name for component in reduced.header.components]
    assert all(first < 178 and second < 178 for component in reduced.header.components for first, second in component.limbs)
