"""Per-clip depth quality report for the dictionary: raw MediaPipe z vs the repaired depth
(world-landmark body depth + wrist-anchored hand depth x1.5 + masked smoothing sigma 2).

Columns: missing-hand fractions, arm-bone CV (2D / raw 3D / repaired 3D), wrist-z noise ratio
(raw / repaired), wrist depth span in shoulder widths (raw / repaired), and a flag when the
repaired depth is still implausible (span > 1 shoulder width) or less rigid than 2D.

    python -m bisindo_depth.depth_report data/pose_original --csv results/depth_report_dictionary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bisindo_reproduction.pose_io import Pose

from .depth_eval import ARM, _cvs, _smooth_z, _wrist_stats
from .depth_repair import reconstruct

SIGMA = 2.0


def clip_row(path: Path) -> dict:
    pose = Pose.from_file(str(path))
    data, conf = np.asarray(pose.body.data.data)[:, 0], pose.body.confidence[:, 0]
    w, h = float(pose.header.dimensions.width), float(pose.header.dimensions.height)
    raw = reconstruct(data, conf, w, h, "scaled")
    rep = _smooth_z(reconstruct(data, conf, w, h, "world"), conf, SIGMA)
    med = lambda v: float(np.median(v)) if v else float("nan")  # noqa: E731
    hf_raw, span_raw = _wrist_stats(raw, conf)
    hf_rep, span_rep = _wrist_stats(rep, conf)
    row = {
        "clip_id": path.stem,
        "frames": int(data.shape[0]),
        "left_hand_missing": float((conf[:, 501] == 0).mean()),
        "right_hand_missing": float((conf[:, 522] == 0).mean()),
        "arm_cv_2d": med(_cvs(raw, conf, ARM, use_z=False)),
        "arm_cv_raw3d": med(_cvs(raw, conf, ARM)),
        "arm_cv_repaired": med(_cvs(rep, conf, ARM)),
        "wrist_hf_raw": med(hf_raw),
        "wrist_hf_repaired": med(hf_rep),
        "wrist_span_raw_sw": med(span_raw),
        "wrist_span_repaired_sw": med(span_rep),
    }
    row["flag"] = bool(row["wrist_span_repaired_sw"] > 1.0 or row["arm_cv_repaired"] > row["arm_cv_2d"])
    return row


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pose_dir")
    p.add_argument("--csv", required=True)
    p.add_argument("--summary", default=None)
    a = p.parse_args(argv)
    rows = [clip_row(f) for f in sorted(Path(a.pose_dir).rglob("*.pose"))]
    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ok = [r for r in rows if np.isfinite(r["arm_cv_2d"]) and np.isfinite(r["arm_cv_repaired"])]
    summary = {
        "clips": len(rows),
        "repaired_more_rigid_than_raw3d": sum(r["arm_cv_repaired"] < r["arm_cv_raw3d"] for r in ok) / len(ok),
        "repaired_more_rigid_than_2d": sum(r["arm_cv_repaired"] < r["arm_cv_2d"] for r in ok) / len(ok),
        "raw_span_over_1sw": float(np.mean([r["wrist_span_raw_sw"] > 1.0 for r in rows if np.isfinite(r["wrist_span_raw_sw"])])),
        "repaired_span_over_1sw": float(np.mean([r["wrist_span_repaired_sw"] > 1.0 for r in rows if np.isfinite(r["wrist_span_repaired_sw"])])),
        "flagged": sum(r["flag"] for r in rows),
        "worst_flagged": [r["clip_id"] for r in sorted((r for r in rows if r["flag"]),
                                                      key=lambda r: -r["wrist_span_repaired_sw"])[:20]],
    }
    if a.summary:
        Path(a.summary).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
