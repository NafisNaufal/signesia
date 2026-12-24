"""Render a 4-panel skeleton video for one dictionary clip: front view, then side views (depth)
as the thesis stores it, as raw MediaPipe gives it, and after the depth repair.

    uv run python scripts/render_depth_video.py ../../data/pose_original/bagaimana.pose out/bagaimana

Writes ``<out>.mp4`` (H.264, for slides) and ``<out>.png`` (a still frame). Skeleton only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

from bisindo_depth.bone_consistency import _HAND  # noqa: E402
from bisindo_depth.depth_eval import _smooth_z  # noqa: E402
from bisindo_depth.depth_repair import reconstruct  # noqa: E402
from bisindo_reproduction.pose_io import Pose  # noqa: E402
from bisindo_reproduction.processing.reduction import FACE_CONTOUR_INDICES  # noqa: E402

BG, INK, QUIET = "#F7F6F2", "#1B2430", "#5B6472"
BEFORE, AFTER = "#C26B2A", "#2B6CB0"
BODY_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
HAND_EDGES = [(501 + a, 501 + b) for a, b in _HAND] + [(522 + a, 522 + b) for a, b in _HAND]
FACE = [33 + i for i in FACE_CONTOUR_INDICES]
POINTS = [11, 12, 13, 14, 15, 16, 23, 24] + list(range(501, 543)) + FACE


def views(path: str):
    pose = Pose.from_file(path)
    data, conf = np.asarray(pose.body.data.data)[:, 0].astype(np.float64), pose.body.confidence[:, 0]
    w, h = float(pose.header.dimensions.width), float(pose.header.dimensions.height)
    det = np.stack([conf[:, i] > (0.5 if i < 33 else 0) for i in range(543)], axis=1)
    ok = det[:, 11] & det[:, 12]
    cx, cy = ((data[ok, 11, :2] + data[ok, 12, :2]) / 2).mean(0)
    scale = np.median(np.linalg.norm(data[ok, 11, :2] - data[ok, 12, :2], axis=-1))
    x, y = (data[:, :543, 0] - cx) / scale, -(data[:, :543, 1] - cy) / scale
    raw = reconstruct(data, conf, w, h, "scaled")[:, :543, 2]
    rep = _smooth_z(reconstruct(data, conf, w, h, "world"), conf, 2.0)[:, :543, 2]

    def centred(z):
        return (z - ((z[ok, 11] + z[ok, 12]) / 2).mean()) / scale

    thesis = data[:, :543, 2] / scale  # what the thesis stores: raw z never put in pixel units
    nan = lambda a: np.where(det, a, np.nan)  # noqa: E731
    return nan(x), nan(y), nan(thesis), nan(centred(raw)), nan(centred(rep))


def draw(ax, h, v, color, i):
    ax.clear()
    ax.set_facecolor(BG)
    for a, b in BODY_EDGES + HAND_EDGES:
        ax.plot([h[i, a], h[i, b]], [v[i, a], v[i, b]], color=color, lw=2.2 if (a, b) in BODY_EDGES else 1.2)
    ax.scatter(h[i, FACE], v[i, FACE], s=3, color=color, alpha=0.6)
    ax.scatter(h[i, POINTS[:50]], v[i, POINTS[:50]], s=8, color=color)


def main(src: str, out: str) -> None:
    x, y, thesis, raw, rep = views(src)
    panels = [("Tampak depan (x, y)", x, INK), ("Samping: data tesis (z hampir 0)", thesis, BEFORE),
              ("Samping: z mentah MediaPipe", raw, BEFORE), ("Samping: setelah perbaikan", rep, AFTER)]
    fig, grid = plt.subplots(2, 2, figsize=(12, 8), dpi=110, facecolor=BG)
    axes = grid.ravel()
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.03, wspace=0.06, hspace=0.22)
    ylim = (-0.95, 1.0)
    xlims = [(-1.8, 1.8), (-2.4, 1.2), (-2.4, 1.2), (-2.4, 1.2)]
    body_zmin = float(np.nanmin(raw[:, [11, 12, 13, 14, 15, 16, 23, 24]]))

    def frame(i):
        for ax, (title, horiz, color), xl in zip(axes, panels, xlims):
            draw(ax, horiz, y, color, i)
            ax.set_ylim(*ylim)
            ax.set_xlim(*xl)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#D9D6CE")
            ax.set_title(title, color=INK, fontsize=17, loc="left")
        for ax in axes[1:]:
            ax.text(0.02, 0.03, "← ke arah kamera", color=QUIET, fontsize=13, transform=ax.transAxes)
        if body_zmin < xlims[2][0]:
            axes[2].text(0.02, 0.92, f"tubuh keluar bingkai: z mentah sampai {body_zmin:.1f} lebar bahu".replace(".", ","),
                         color=BEFORE, fontsize=12, transform=axes[2].transAxes)
        axes[0].text(0.02, 0.03, f"frame {i + 1}/{len(x)}", color=QUIET, fontsize=13, transform=axes[0].transAxes)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "23"])
    with writer.saving(fig, str(out.with_suffix(".mp4")), dpi=110):
        for i in range(len(x)):
            frame(i)
            writer.grab_frame()
    span = np.nanmax(np.abs(rep[:, [15, 16]]), axis=1)
    frame(int(np.nanargmax(span)))
    fig.savefig(out.with_suffix(".png"), facecolor=BG)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
