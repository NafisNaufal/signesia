from types import SimpleNamespace

import cv2
import numpy as np

from bisindo_reproduction.pose_io import PoseHeader, PoseHeaderComponent, PoseHeaderDimensions
from bisindo_reproduction.visualization.raw_overlay import draw_pose_overlay


def test_draw_pose_overlay_uses_visible_points_and_limbs():
    header = PoseHeader(
        version=0.2,
        dimensions=PoseHeaderDimensions(100, 100),
        components=[
            PoseHeaderComponent(
                name="POSE_LANDMARK",
                points=["a", "b"],
                limbs=[(0, 1)],
                colors=[(255, 0, 0)],
            ),
        ],
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    coordinates = np.array([[10, 20, 0], [80, 20, 0]], dtype=np.float32)
    confidence = np.array([1, 1], dtype=np.float32)

    rendered = draw_pose_overlay(frame, coordinates, confidence, header)

    assert rendered.shape == frame.shape
    assert np.count_nonzero(rendered) > 0
    # Header RGB red is rendered as BGR red by OpenCV after conversion.
    assert rendered[20, 45, 2] > 0


def test_draw_pose_overlay_omits_missing_points():
    header = PoseHeader(
        version=0.2,
        dimensions=PoseHeaderDimensions(40, 40),
        components=[
            PoseHeaderComponent(
                name="POSE_LANDMARK",
                points=["a"],
                limbs=[],
                colors=[(255, 0, 0)],
            ),
        ],
    )
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    coordinates = np.array([[20, 20, 0]], dtype=np.float32)
    confidence = np.array([0], dtype=np.float32)
    rendered = draw_pose_overlay(frame, coordinates, confidence, header)
    assert np.count_nonzero(rendered) == 0
