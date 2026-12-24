"""Export the dictionary as thesis-style processed poses WITH usable depth.

Identical to the thesis pipeline (178-point reduction -> cubic-spline interpolation ->
shoulder-width normalization) except that z is first replaced by the repaired depth:
pose-world body depth in pixel units, wrist-anchored hand depth x1.5, masked Gaussian
smoothing (sigma 2) of z only. x and y are untouched. In the thesis output z is ~4 orders of
magnitude below x (raw z was never put in pixel units); here it is on the same scale.

    python -m bisindo_depth.export_repaired data/pose_original data/pose_processed_depth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bisindo_reproduction.pose_io import Pose
from bisindo_reproduction.processing.interpolation import interpolate_pose
from bisindo_reproduction.processing.normalization import normalize_pose
from bisindo_reproduction.processing.reduction import reduce_holistic

from .depth_eval import _smooth_z
from .depth_repair import reconstruct

SIGMA = 2.0


def repair_pose(pose: Pose, sigma: float = SIGMA) -> Pose:
    data, conf = pose.body.data.data, pose.body.confidence
    w, h = float(pose.header.dimensions.width), float(pose.header.dimensions.height)
    rec = _smooth_z(reconstruct(data[:, 0], conf[:, 0], w, h, "world"), conf[:, 0], sigma)
    data[:, 0, :543, 2] = rec[:, :543, 2]
    return pose


def export_one(src: Path, dst: Path, interpolate: bool = True) -> dict:
    pose = repair_pose(Pose.from_file(str(src)))
    reduced = reduce_holistic(pose)
    staged = interpolate_pose(reduced) if interpolate else reduced
    out = normalize_pose(staged)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.write_file(str(dst))
    d = np.asarray(out.body.data.filled(np.nan))[:, 0]
    return {"clip": src.stem, "frames": int(d.shape[0]),
            "x_spread": float(np.nanpercentile(d[..., 0], 95) - np.nanpercentile(d[..., 0], 5)),
            "z_spread": float(np.nanpercentile(d[..., 2], 95) - np.nanpercentile(d[..., 2], 5))}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src_dir")
    p.add_argument("dst_dir")
    p.add_argument("--no-interpolate", action="store_true")
    p.add_argument("--summary", default=None)
    a = p.parse_args(argv)
    rows = [export_one(f, Path(a.dst_dir) / f.name, not a.no_interpolate)
            for f in sorted(Path(a.src_dir).glob("*.pose"))]
    summary = {"clips": len(rows), "frames": sum(r["frames"] for r in rows),
               "median_x_spread": float(np.median([r["x_spread"] for r in rows])),
               "median_z_spread": float(np.median([r["z_spread"] for r in rows]))}
    if a.summary:
        Path(a.summary).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
