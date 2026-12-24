"""Rig definition for the mannequin avatar (plain Python: no Blender import, shared by the export and Blender scripts).

The rig is a bone tree driven from MediaPipe landmarks by aiming each bone at its child landmark, with fixed
bone lengths (median of the repaired skeleton over the whole dictionary, in shoulder widths). Both characters
in a render use the same rig, so only the depth input differs. Landmark index ``S`` (= 543) is the shoulder midpoint.
"""

from __future__ import annotations

import math

S = 543  # shoulder midpoint, appended after the 543 MediaPipe points
FACE0 = 33  # face-mesh landmark k is point FACE0 + k in the 543-point layout (pose 0-32, face 33-500, hands 501-542)
CHIN, FOREHEAD, EYE_R, EYE_L = FACE0 + 152, FACE0 + 10, FACE0 + 33, FACE0 + 263  # EYE_R/EYE_L: outer corners (subject right/left)
LEFT_HAND, RIGHT_HAND = 501, 522
TORSO_LENGTH = 1.05  # shoulder-width units; hips are rarely in frame, so the torso is a fixed bust

FINGERS = {"thumb": 1, "index": 5, "middle": 9, "ring": 13, "pinky": 17}
_FAN = {"thumb": (1.0, -0.9), "index": (1.0, -0.25), "middle": (1.0, 0.0), "ring": (1.0, 0.2), "pinky": (1.0, 0.45)}


def _unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def bones() -> list[dict]:
    """Parent-first list of bone specs.

    kind: ``chest`` / ``head`` are driven by a two-vector frame, ``aim`` bones point from landmark a to b.
    attach: ``head`` = starts at the parent's head, ``tail`` = starts at the parent's tail, None = root.
    """

    out = [dict(name="chest", kind="chest", parent=None, attach=None, rest=(0, 0, -1), key=None, radius=0.0, group="body")]
    for side, sgn, sh, el, wr, hand in (("L", 1, 11, 13, 15, LEFT_HAND), ("R", -1, 12, 14, 16, RIGHT_HAND)):
        out += [
            dict(name=f"clav{side}", kind="aim", pair=(S, sh), parent="chest", attach="head", rest=(sgn, 0, 0), key="clav", radius=0.12, group="body"),
            dict(name=f"upper{side}", kind="aim", pair=(sh, el), parent=f"clav{side}", attach="tail", rest=(sgn, 0, 0), key="upper", radius=0.105, group="body"),
            dict(name=f"fore{side}", kind="aim", pair=(el, wr), parent=f"upper{side}", attach="tail", rest=(sgn, 0, 0), key="fore", radius=0.088, group="body"),
        ]
        for finger, first in FINGERS.items():
            fx, fy = _FAN[finger]
            rest = _unit((sgn * fx, fy, 0.0))
            chain = [0, first, first + 1, first + 2, first + 3]
            for i, (a, b) in enumerate(zip(chain, chain[1:])):
                out.append(dict(
                    name=f"h{side}_{a}_{b}", kind="aim", pair=(hand + a, hand + b),
                    parent=f"fore{side}" if i == 0 else f"h{side}_{chain[i - 1]}_{a}",
                    attach="tail", rest=rest, key=f"hand_{a}_{b}",
                    radius=0.042 if i == 0 else 0.028 - 0.003 * i, group=f"hand{side}"))
    out += [
        dict(name="neck", kind="aim", pair=(S, CHIN), parent="chest", attach="head", rest=(0, 0, 1), key="neck", radius=0.07, group="body"),
        dict(name="head", kind="head", pair=(CHIN, FOREHEAD), parent="neck", attach="tail", rest=(0, 0, 1), key="head", radius=0.0, group="body"),
    ]
    return out


def length_pairs() -> dict[str, list[tuple[int, int]]]:
    """Landmark pairs whose distance defines each length key (pooled over left/right)."""

    pairs: dict[str, list[tuple[int, int]]] = {}
    for b in bones():
        if b["key"] and b["kind"] in ("aim", "head"):
            pairs.setdefault(b["key"], []).append(tuple(b["pair"]))
    return pairs
