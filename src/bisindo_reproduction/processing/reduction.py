"""Stage 2: reproduce the thesis's 576 -> 178 landmark reduction.

The retained names and face list are taken from ``docs/Skripsi.pdf``
pp. 53-55 and pp. 89-91 (Tabel 5.30).  The literal face list contains 128
indices; the thesis's nearby prose incorrectly calls it 110 in one place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from ..extraction.holistic import RAW_COMPONENT_NAMES, raw_holistic_header
from ..pose_io import Pose, PoseBody, PoseHeader, PoseHeaderComponent


RAW_BODY_COMPONENT = "POSE_LANDMARK"
FACE_COMPONENT = "FACE_LANDMARKS"
LEFT_HAND_COMPONENT = "LEFT_HAND_LANDMARKS"
RIGHT_HAND_COMPONENT = "RIGHT_HAND_LANDMARKS"
WORLD_COMPONENT = "POSE_WORLD_LANDMARKS"

BODY_IGNORE_NAMES = (
    "EAR",
    "NOSE",
    "MOUTH",
    "EYE",
    "THUMB",
    "PINKY",
    "INDEX",
    "KNEE",
    "ANKLE",
    "HEEL",
    "FOOT_INDEX",
)

FACE_CONTOUR_INDICES = (
    0,
    7,
    10,
    13,
    14,
    17,
    21,
    33,
    37,
    39,
    40,
    46,
    52,
    53,
    54,
    55,
    58,
    61,
    63,
    65,
    66,
    67,
    70,
    78,
    80,
    81,
    82,
    84,
    87,
    88,
    91,
    93,
    95,
    103,
    105,
    107,
    109,
    127,
    132,
    133,
    136,
    144,
    145,
    146,
    148,
    149,
    150,
    152,
    153,
    154,
    155,
    157,
    158,
    159,
    160,
    161,
    162,
    163,
    172,
    173,
    176,
    178,
    181,
    185,
    191,
    234,
    246,
    249,
    251,
    263,
    267,
    269,
    270,
    276,
    282,
    283,
    284,
    285,
    288,
    291,
    293,
    295,
    296,
    297,
    300,
    308,
    310,
    311,
    312,
    314,
    317,
    318,
    321,
    323,
    324,
    332,
    334,
    336,
    338,
    356,
    361,
    362,
    365,
    373,
    374,
    375,
    377,
    378,
    379,
    380,
    381,
    382,
    384,
    385,
    386,
    387,
    388,
    389,
    390,
    397,
    398,
    400,
    402,
    405,
    409,
    415,
    454,
    466,
)

REDUCED_COMPONENT_NAMES = (
    RAW_BODY_COMPONENT,
    FACE_COMPONENT,
    LEFT_HAND_COMPONENT,
    RIGHT_HAND_COMPONENT,
)
REDUCED_LANDMARK_COUNTS = (8, 128, 21, 21)
REDUCED_LANDMARK_COUNT = sum(REDUCED_LANDMARK_COUNTS)


def _component_by_name(header: PoseHeader, name: str) -> PoseHeaderComponent:
    for component in header.components:
        if component.name == name:
            return component
    raise KeyError(f"Missing component {name!r}; got {[c.name for c in header.components]}")


def _component_offset(header: PoseHeader, name: str) -> int:
    offset = 0
    for component in header.components:
        if component.name == name:
            return offset
        offset += len(component.points)
    raise KeyError(name)


def _selected_body_points(component: PoseHeaderComponent) -> list[str]:
    selected = [
        point
        for point in component.points
        if all(ignored not in point for ignored in BODY_IGNORE_NAMES)
    ]
    if len(selected) != REDUCED_LANDMARK_COUNTS[0]:
        raise AssertionError(f"Expected 8 retained body points, got {selected}")
    return selected


def _face_point_names(component: PoseHeaderComponent) -> list[str]:
    expected = [str(index) for index in FACE_CONTOUR_INDICES]
    if not all(name in component.points for name in expected):
        raise ValueError("Raw face component does not contain the thesis face indices")
    return expected


def _subset_component(component: PoseHeaderComponent, selected_points: Iterable[str]) -> PoseHeaderComponent:
    points = list(selected_points)
    if len(points) != len(set(points)):
        raise ValueError(f"Duplicate points in reduction mapping for {component.name}")
    point_indices = {point: index for index, point in enumerate(component.points)}
    missing = [point for point in points if point not in point_indices]
    if missing:
        raise ValueError(f"Missing {component.name} points: {missing}")
    index_mapping = {point_indices[point]: index for index, point in enumerate(points)}
    limbs = [
        (index_mapping[first], index_mapping[second])
        for first, second in component.limbs
        if first in index_mapping and second in index_mapping
    ]
    return PoseHeaderComponent(
        name=component.name,
        points=points,
        limbs=limbs,
        colors=[tuple(color) for color in component.colors],
        point_format=component.point_format,
    )


def reduction_mapping(header: PoseHeader) -> tuple[list[str], list[int], list[PoseHeaderComponent]]:
    """Return output point names, raw indices, and the reduced header pieces."""

    if header.total_points != 576:
        raise ValueError(f"Stage 2 expects 576 raw points, got {header.total_points}")
    if [component.name for component in header.components] != list(RAW_COMPONENT_NAMES):
        raise ValueError(
            "Stage 2 expects raw thesis component order "
            f"{list(RAW_COMPONENT_NAMES)}, got {[c.name for c in header.components]}"
        )

    body = _component_by_name(header, RAW_BODY_COMPONENT)
    face = _component_by_name(header, FACE_COMPONENT)
    left_hand = _component_by_name(header, LEFT_HAND_COMPONENT)
    right_hand = _component_by_name(header, RIGHT_HAND_COMPONENT)

    selected_by_component = {
        RAW_BODY_COMPONENT: _selected_body_points(body),
        FACE_COMPONENT: _face_point_names(face),
        LEFT_HAND_COMPONENT: list(left_hand.points),
        RIGHT_HAND_COMPONENT: list(right_hand.points),
    }
    names: list[str] = []
    indices: list[int] = []
    reduced_components: list[PoseHeaderComponent] = []
    for component_name in REDUCED_COMPONENT_NAMES:
        component = _component_by_name(header, component_name)
        selected = selected_by_component[component_name]
        names.extend(selected)
        offset = _component_offset(header, component_name)
        indices.extend(offset + component.points.index(point) for point in selected)
        reduced_components.append(_subset_component(component, selected))

    if len(names) != REDUCED_LANDMARK_COUNT or len(indices) != REDUCED_LANDMARK_COUNT:
        raise AssertionError("Reduction mapping does not produce 178 points")
    if len(FACE_CONTOUR_INDICES) != 128 or len(set(FACE_CONTOUR_INDICES)) != 128:
        raise AssertionError("The frozen thesis face list must contain 128 unique indices")
    return names, indices, reduced_components


def reduce_holistic(pose: Pose) -> Pose:
    """Reduce one raw Holistic pose without interpolation or normalization."""

    names, indices, components = reduction_mapping(pose.header)
    data = np.take(pose.body.data.data, indices, axis=2).copy()
    confidence = np.take(pose.body.confidence, indices, axis=2).copy()
    header = PoseHeader(
        version=pose.header.version,
        dimensions=pose.header.dimensions,
        components=components,
    )
    reduced = Pose(header=header, body=PoseBody(pose.body.fps, data, confidence))
    if reduced.header.total_points != len(names):
        raise AssertionError("Reduced header/data point count mismatch")
    return reduced


def reduce_pose_file(input_path: str | Path, output_path: str | Path) -> dict[str, object]:
    """Read, reduce, and write one raw pose file."""

    source = Pose.from_file(str(input_path))
    reduced = reduce_holistic(source)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    reduced.write_file(str(destination))
    return {
        "input": str(input_path),
        "output": str(output_path),
        "frames": int(reduced.body.data.shape[0]),
        "fps": reduced.body.fps,
        "input_landmarks": source.header.total_points,
        "output_landmarks": reduced.header.total_points,
        "output_components": [
            {"name": component.name, "points": len(component.points)}
            for component in reduced.header.components
        ],
    }
