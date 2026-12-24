"""Rotating 3D skeleton video: raw MediaPipe depth (left) vs repaired depth (right), one clip.

    uv run --with matplotlib python scripts/render_3d_video.py ../../data/pose_original/bagaimana.pose out/bagaimana_3d

The clip plays twice while the camera swings +-55 degrees around the front view. Writes ``<out>.mp4`` (H.264)
and ``<out>.png`` (a still at an oblique angle). Skeleton only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from render_depth_video import AFTER, BEFORE, BG, BODY_EDGES, FACE, HAND_EDGES, INK, QUIET, views  # noqa: E402

XL, ZL, YL = (-1.6, 1.6), (-2.4, 1.0), (-0.95, 1.0)  # x, depth, up (shoulder widths)


def draw3d(ax, x, y, z, color, i, title, azim):
    ax.clear()
    ax.set_facecolor(BG)
    for a, b in BODY_EDGES + HAND_EDGES:
        ax.plot([x[i, a], x[i, b]], [z[i, a], z[i, b]], [y[i, a], y[i, b]], color=color,
                lw=2.6 if (a, b) in BODY_EDGES else 1.7)
    ax.scatter(x[i, FACE], z[i, FACE], y[i, FACE], s=4, color=color, alpha=0.6, depthshade=False)
    # floor shadow of the wrists' depth path so far, to make depth readable
    for w in (15, 16):
        ax.plot(x[: i + 1, w], z[: i + 1, w], np.full(i + 1, YL[0]), color=color, lw=0.8, alpha=0.35)
    ax.set_xlim(*XL)
    ax.set_ylim(*ZL)
    ax.set_zlim(*YL)
    ax.set_box_aspect((XL[1] - XL[0], ZL[1] - ZL[0], YL[1] - YL[0]))
    ax.view_init(elev=14, azim=azim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0.93, 0.94, 0.95, 0.6))
        pane.set_edgecolor("#D9D6CE")
    ax.set_title(title, color=INK, fontsize=17, loc="left", pad=2)


def main(src: str, out: str) -> None:
    x, y, _thesis, raw, rep = views(src)
    clipped = bool(np.nanmin(raw) < ZL[0] or np.nanmax(raw) > ZL[1])
    raw = np.clip(raw, *ZL)  # display only: raw depth beyond the box is pinned to its wall
    n = len(x)
    fig = plt.figure(figsize=(12, 6.2), dpi=110, facecolor=BG)
    axl = fig.add_subplot(1, 2, 1, projection="3d")
    axr = fig.add_subplot(1, 2, 2, projection="3d")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.92, bottom=0.04, wspace=0.0)
    note = fig.text(0.01, 0.015, "", color=QUIET, fontsize=12)

    def frame(k, azim):
        i = k % n
        draw3d(axl, x, y, raw, BEFORE, i, "3D: z mentah MediaPipe", azim)
        draw3d(axr, x, y, rep, AFTER, i, "3D: setelah perbaikan", azim)
        extra = " · z mentah yang melewati kotak ditempel di dinding kotak" if clipped else ""
        note.set_text(f"frame {i + 1}/{n} · garis tipis di lantai = jejak pergelangan{extra}")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 2 * n
    writer = FFMpegWriter(fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "23"])
    with writer.saving(fig, str(out.with_suffix(".mp4")), dpi=110):
        for k in range(total):
            frame(k, -90 + 55 * np.sin(2 * np.pi * k / total))  # swing between front-left and front-right
            writer.grab_frame()
    frame(int(n * 0.6), -50)
    fig.savefig(out.with_suffix(".png"), facecolor=BG)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
