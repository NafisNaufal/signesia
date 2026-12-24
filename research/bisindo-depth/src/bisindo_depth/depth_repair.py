"""Depth reconstruction variants on raw 576-point MediaPipe poses (RQ4).

All variants return image-layout coordinates (points 0-542) with x, y in pixels and z in the
same pixel-like unit, so the thesis reduction / normalization can be applied afterwards.

* ``scaled``     z * width everywhere (MediaPipe's documented "z on the scale of x").
* ``calibrated`` body z * width * alpha_body; hand z (relative to the wrist) * width * alpha_hand,
                 anchored to the calibrated pose-wrist depth. Default alphas are the bone-rigidity
                 optima measured on the 1,033-clip BISINDO dictionary (body 0.3, hands 1.5).
* ``world``      body z from MediaPipe pose-WORLD landmarks (metric, hip-centred) converted to
                 pixels with a per-clip pixels-per-metre factor (image shoulder width in px over
                 world shoulder width in m); hands anchored to that wrist depth as above.

In ``calibrated`` and ``world`` the face mesh (relative depth around the face) is anchored the
same way, to the pose nose depth, so the head is not left floating at depth 0.

The thesis extraction multiplied world x, y by W, H; that is undone before use.
"""

from __future__ import annotations

import numpy as np

_WORLD = 543
_LH, _RH = slice(501, 522), slice(522, 543)
_L_WRIST, _R_WRIST, _L_SH, _R_SH, _NOSE = 15, 16, 11, 12, 0
_FACE = slice(33, 501)
ALPHA_BODY, ALPHA_HAND = 0.3, 1.5


def _pixels_per_metre(d: np.ndarray, conf: np.ndarray) -> float:
    ok = (conf[:, _L_SH] > 0.5) & (conf[:, _R_SH] > 0.5)
    if ok.sum() == 0:
        return float("nan")
    img = np.linalg.norm(d[ok, _L_SH, :2] - d[ok, _R_SH, :2], axis=-1)
    wl = np.linalg.norm(d[ok, _WORLD + _L_SH] - d[ok, _WORLD + _R_SH], axis=-1)
    return float(np.median(img) / max(np.median(wl), 1e-9))


def reconstruct(data: np.ndarray, conf: np.ndarray, width: float, height: float, mode: str,
                alpha_body: float = ALPHA_BODY, alpha_hand: float = ALPHA_HAND) -> np.ndarray:
    """``data`` (T, 576, 3) raw thesis layout, ``conf`` (T, 576). Returns a corrected copy."""

    d = data.astype(np.float64).copy()
    d[:, _WORLD:, 0] /= width
    d[:, _WORLD:, 1] /= height
    hand_rel = d[:, :_WORLD, 2] * width  # all image z in pixel-like units
    if mode == "scaled":
        d[:, :_WORLD, 2] = hand_rel
        return d
    if mode == "calibrated":
        d[:, :33, 2] = hand_rel[:, :33] * alpha_body
    elif mode == "world":
        ppm = _pixels_per_metre(d, conf)
        d[:, :33, 2] = d[:, _WORLD:_WORLD + 33, 2] * ppm
    else:
        raise ValueError(f"unknown depth repair mode {mode!r}")
    for hand, wrist in ((_LH, _L_WRIST), (_RH, _R_WRIST)):
        present = conf[:, hand] > 0
        wrist_z = np.where(conf[:, wrist] > 0, d[:, wrist, 2], 0.0)
        d[:, hand, 2] = np.where(present, hand_rel[:, hand] * alpha_hand + wrist_z[:, None], 0.0)
    face_present = conf[:, _FACE] > 0
    nose_z = np.where(conf[:, _NOSE] > 0, d[:, _NOSE, 2], 0.0)
    d[:, _FACE, 2] = np.where(face_present, hand_rel[:, _FACE] + nose_z[:, None], 0.0)
    return d
