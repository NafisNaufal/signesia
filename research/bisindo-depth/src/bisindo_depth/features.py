"""Clip-level pose features shared by every data source.

Pipeline per clip (methods from the thesis; cite Afkaar 2026 in the paper):
raw 576-point MediaPipe pose -> [depth handling] -> thesis 178-point reduction -> optional
cubic-spline interpolation (thesis fallback rules) -> shoulder-width normalization -> selected
points. Missing points stay zero with ``conf == 0`` so models can mask them.

Depth modes (RQ4, the z-axis study):
* ``none``     2D x, y only (default for the pretraining study).
* ``thesis``   x, y, z exactly as the thesis stores them: x, y in pixels but z in MediaPipe's raw
               normalised units, so after normalization z is ~4 orders of magnitude below x.
* ``scaled``   z multiplied by the frame width first. MediaPipe documents z as using roughly the
               same scale as x (normalised by width), so this puts all axes in one unit.
* ``anchored`` ``scaled`` plus depth anchoring: MediaPipe hand z is relative to the wrist (the
               wrist's z is ~0), so the pose wrist depth is added to every point of that hand.
* ``handlocal`` ``scaled`` but body (pose) z set to 0: keeps only finger depth relative to the
               wrist (hand shape), drops the noisiest depth source (pose z).
* ``calibrated`` / ``world``  repaired depth from :mod:`bisindo_depth.depth_repair` (body z rescaled by
               the bone-rigidity optimum, or taken from metric pose-world landmarks; hands anchored).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bisindo_reproduction.pose_io import Pose
from bisindo_reproduction.processing.interpolation import interpolate_pose
from bisindo_reproduction.processing.normalization import normalize_pose, shoulder_indices
from bisindo_reproduction.processing.reduction import REDUCED_LANDMARK_COUNTS, reduce_holistic

_BODY, _FACE, _LEFT, _RIGHT = REDUCED_LANDMARK_COUNTS  # 8, 128, 21, 21
_FACE_END = _BODY + _FACE

# Reduced layout: [body 0-7 | face 8-135 | left hand 136-156 | right hand 157-177].
POINT_SETS: dict[str, list[int]] = {
    # Shoulders, elbows, wrists, hips + both hands; shared by BISINDO and ASL sources.
    "body_hands": list(range(_BODY)) + list(range(_FACE_END, _FACE_END + _LEFT + _RIGHT)),
    "full178": list(range(_BODY + _FACE + _LEFT + _RIGHT)),
}

# Raw 576 layout: pose 0-32 | face 33-500 | left hand 501-521 | right hand 522-542 | world 543-575.
_RAW_LEFT_HAND = slice(501, 522)
_RAW_RIGHT_HAND = slice(522, 543)
_RAW_LEFT_WRIST, _RAW_RIGHT_WRIST = 15, 16  # MediaPipe PoseLandmark LEFT_WRIST / RIGHT_WRIST
_RAW_IMAGE_POINTS = slice(0, 543)  # world landmarks (543-575) are metric; never rescaled here
DEPTH_MODES = ("none", "thesis", "scaled", "anchored", "handlocal", "calibrated", "world")
_RAW_POSE = slice(0, 33)


@dataclass(frozen=True)
class FeatureConfig:
    point_set: str = "body_hands"
    interpolate: bool = False
    depth: str = "none"
    norm_scale: str = "xyz"  # "xyz" = thesis 3D shoulder distance; "xy" = 2D distance

    def __post_init__(self) -> None:
        if self.depth not in DEPTH_MODES:
            raise ValueError(f"depth must be one of {DEPTH_MODES}")
        if self.norm_scale not in ("xyz", "xy"):
            raise ValueError("norm_scale must be 'xyz' or 'xy'")

    @property
    def channels(self) -> int:
        return 2 if self.depth == "none" else 3

    @property
    def tag(self) -> str:
        parts = [self.point_set, "spline" if self.interpolate else "raw"]
        if self.depth != "none":
            parts.append(f"z{self.depth}")
        if self.norm_scale != "xyz":
            parts.append(f"norm{self.norm_scale}")
        return "-".join(parts)


def apply_depth_mode(pose: Pose, depth: str) -> Pose:
    """Rescale / anchor raw z in place (raw 576 layout) and return the pose."""

    if depth in ("none", "thesis"):
        return pose
    data = pose.body.data.data  # underlying ndarray (frames, people, points, 3)
    conf = pose.body.confidence
    width = float(pose.header.dimensions.width)
    if depth in ("calibrated", "world"):
        from .depth_repair import reconstruct

        rec = reconstruct(data[:, 0], conf[:, 0], width, float(pose.header.dimensions.height), depth)
        data[:, 0, _RAW_IMAGE_POINTS, 2] = rec[:, _RAW_IMAGE_POINTS, 2]
        return pose
    data[:, :, _RAW_IMAGE_POINTS, 2] *= width
    if depth == "handlocal":
        data[:, :, _RAW_POSE, 2] = 0.0
    if depth == "anchored":
        for hand, wrist in ((_RAW_LEFT_HAND, _RAW_LEFT_WRIST), (_RAW_RIGHT_HAND, _RAW_RIGHT_WRIST)):
            wrist_z = data[:, :, wrist, 2] * (conf[:, :, wrist] > 0)
            present = conf[:, :, hand] > 0
            data[:, :, hand, 2] += np.where(present, wrist_z[..., None], 0.0)
    return pose


def _normalize_xy_scale(pose: Pose) -> Pose:
    """Thesis centring (3D shoulder midpoint) but scale from the 2D shoulder distance."""

    right, left = shoulder_indices(pose)
    view = pose.body.points_perspective()
    center = ((view[left] + view[right]) / 2).mean(axis=(0, 1))
    distance = (((view[left][..., :2] - view[right][..., :2]) ** 2).sum(-1) ** 0.5).mean()
    pose.body.data = (pose.body.data - center) / distance
    return pose


def pose_to_features(pose: Pose, config: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return ``coords`` (T, P, C) float32 with C = 2 or 3, and ``conf`` (T, P) float32."""

    apply_depth_mode(pose, config.depth)
    reduced = reduce_holistic(pose)
    staged = interpolate_pose(reduced) if config.interpolate else reduced
    normalized = normalize_pose(staged) if config.norm_scale == "xyz" else _normalize_xy_scale(staged)
    coords_all = np.asarray(normalized.body.data.filled(0.0))
    if not np.isfinite(coords_all).all():
        raise ValueError("normalization produced non-finite values (shoulders never detected?)")
    points = POINT_SETS[config.point_set]
    coords = coords_all[:, 0, points, : config.channels].astype(np.float32)
    conf = normalized.body.confidence[:, 0, points].astype(np.float32)
    coords[conf == 0] = 0.0
    return coords, conf


def pose_file_to_features(path: str, config: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    return pose_to_features(Pose.from_file(path), config)
