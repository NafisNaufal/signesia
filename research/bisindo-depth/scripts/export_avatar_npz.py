"""Export one clip's joint positions for the Blender avatar: raw MediaPipe depth vs repaired depth.

    uv run --with matplotlib python scripts/export_avatar_npz.py ../../data/pose_original/bagaimana.pose out/bagaimana_avatar.npz

Arrays are (T, 543) in shoulder widths, x right, y up, depth with smaller = closer to the camera;
undetected points are NaN. ``raw`` is MediaPipe's z scaled to the image (the "before"), ``rep`` the repaired z.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from render_depth_video import BODY_EDGES, FACE, HAND_EDGES, views  # noqa: E402

if __name__ == "__main__":
    x, y, _thesis, raw, rep = views(sys.argv[1])
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sys.argv[2], x=x, y=y, raw=raw, rep=rep, body_edges=np.array(BODY_EDGES),
                        hand_edges=np.array(HAND_EDGES), face=np.array(FACE))
    print(sys.argv[2], x.shape)
