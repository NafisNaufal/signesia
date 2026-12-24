"""Depth (z-axis) audit of raw 576-point MediaPipe poses (RQ4).

All axes are compared in one unit: x, y are stored in pixels and MediaPipe documents z as
using roughly the same scale as x (normalised by image width), so z is multiplied by each
file's frame width. Only frames where a point is detected count (pose visibility > 0.5,
hands/face: component present); second differences use triples of detected frames.

Reported per component and axis:
* ``jitter_over_range`` median |2nd difference| / median per-clip p95-p5 spread
* ``hf_ratio``          sum(2nd diff^2) / sum(1st diff^2); > 1 = jumps larger than motion
Plus per-landmark z/xy jitter ratios, hand z noise by hand-speed tertile, and per-clip hand
noise scores (CSV) for linking depth noise to recognition errors.

    python -m bisindo_depth.z_audit POSE_DIR --out results.json --clips clips.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bisindo_reproduction.pose_io import Pose

COMPONENTS = {
    "upper_body": [11, 12, 13, 14, 15, 16, 23, 24],
    "face": list(range(33, 501)),
    "left_hand": list(range(501, 522)),
    "right_hand": list(range(522, 543)),
}
HANDS = COMPONENTS["left_hand"] + COMPONENTS["right_hand"]
LANDMARKS = COMPONENTS["upper_body"] + HANDS  # the 50 points the models use


def _detected(conf: np.ndarray, idx: list[int]) -> np.ndarray:
    threshold = 0.5 if idx[0] < 33 else 0.0
    return conf[:, idx] > threshold


def _second_first(v: np.ndarray, det: np.ndarray):
    ok3 = det[2:] & det[1:-1] & det[:-2]
    ok2 = det[1:] & det[:-1]
    d2 = v[2:] - 2 * v[1:-1] + v[:-2]
    d1 = v[1:] - v[:-1]
    return d2, ok3, d1, ok2


def audit(pose_dir: str | Path) -> tuple[dict, list[dict]]:
    stats = {c: {a: {"jit": [], "rng": [], "d1": 0.0, "d2": 0.0} for a in "xyz"} for c in COMPONENTS}
    per_lm = {i: {"z": [], "xy": []} for i in LANDMARKS}
    speed_bins: dict[int, list[float]] = {0: [], 1: [], 2: []}
    clips, speeds_all = [], []
    files = sorted(Path(pose_dir).rglob("*.pose"))
    hand_records = []
    for path in files:
        pose = Pose.from_file(str(path))
        d = np.asarray(pose.body.data.data)[:, 0].astype(np.float64).copy()
        conf = pose.body.confidence[:, 0]
        d[:, :543, 2] *= float(pose.header.dimensions.width)
        if d.shape[0] < 3:
            continue
        for name, idx in COMPONENTS.items():
            det = _detected(conf, idx)
            for ai, axis in enumerate("xyz"):
                d2, ok3, d1, ok2 = _second_first(d[:, idx, ai], det)
                s = stats[name][axis]
                if ok3.any():
                    s["jit"].append(np.median(np.abs(d2[ok3])))
                    s["d2"] += float((d2[ok3] ** 2).sum())
                if ok2.any():
                    s["d1"] += float((d1[ok2] ** 2).sum())
                if det.any():
                    vals = d[:, idx, ai][det]
                    s["rng"].append(np.percentile(vals, 95) - np.percentile(vals, 5))
        for i in LANDMARKS:
            det = _detected(conf, [i])[:, 0]
            dz, ok3, _, _ = _second_first(d[:, i, 2], det)
            dx, _, _, _ = _second_first(d[:, i, 0], det)
            dy, _, _, _ = _second_first(d[:, i, 1], det)
            if ok3.sum() >= 3:
                per_lm[i]["z"].append(np.median(np.abs(dz[ok3])))
                per_lm[i]["xy"].append(np.median(np.hypot(dx[ok3], dy[ok3]) / np.sqrt(2)))
        # hands: per-clip noise score and noise by hand speed
        det = _detected(conf, HANDS)
        dz, ok3, _, _ = _second_first(d[:, HANDS, 2], det)
        dx, _, _, _ = _second_first(d[:, HANDS, 0], det)
        dy, _, _, _ = _second_first(d[:, HANDS, 1], det)
        speed = np.hypot(d[1:-1, HANDS, 0] - d[:-2, HANDS, 0], d[1:-1, HANDS, 1] - d[:-2, HANDS, 1])
        if ok3.any():
            z_noise, xy_noise = np.median(np.abs(dz[ok3])), np.median(np.hypot(dx[ok3], dy[ok3]) / np.sqrt(2))
            clips.append({"clip_id": path.stem, "hand_z_jitter": float(z_noise), "hand_xy_jitter": float(xy_noise),
                          "hand_z_over_xy": float(z_noise / max(xy_noise, 1e-9)),
                          "hand_detected_frac": float(det.any(axis=1).mean())})
            hand_records.append((speed[ok3], np.abs(dz[ok3]), np.hypot(dx[ok3], dy[ok3]) / np.sqrt(2)))
            speeds_all.append(speed[ok3])
    # speed tertiles over all hand triples
    if speeds_all:
        cuts = np.percentile(np.concatenate(speeds_all), [33.3, 66.7])
        for sp, az, axy in hand_records:
            b = np.digitize(sp, cuts)
            for t in range(3):
                sel = b == t
                if sel.any():
                    speed_bins[t].append(float(np.median(az[sel]) / max(np.median(axy[sel]), 1e-9)))
    summary: dict = {"files": len(files), "components": {}, "per_landmark_z_over_xy": {},
                     "hand_z_over_xy_by_speed_tertile": {}}
    for name in COMPONENTS:
        summary["components"][name] = {}
        for axis in "xyz":
            s = stats[name][axis]
            if s["jit"]:
                summary["components"][name][axis] = {
                    "median_jitter": float(np.median(s["jit"])), "median_range": float(np.median(s["rng"])),
                    "jitter_over_range": float(np.median(s["jit"]) / np.median(s["rng"])),
                    "hf_ratio": s["d2"] / s["d1"] if s["d1"] else None}
    for i, v in per_lm.items():
        if v["z"]:
            summary["per_landmark_z_over_xy"][str(i)] = float(np.median(v["z"]) / max(np.median(v["xy"]), 1e-9))
    for t, name in enumerate(("slow", "medium", "fast")):
        if speed_bins[t]:
            summary["hand_z_over_xy_by_speed_tertile"][name] = float(np.median(speed_bins[t]))
    return summary, clips


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pose_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--clips", default=None, help="per-clip hand noise CSV")
    a = p.parse_args(argv)
    summary, clips = audit(a.pose_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=1) + "\n")
    if a.clips and clips:
        with open(a.clips, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(clips[0]))
            writer.writeheader()
            writer.writerows(clips)
    comps = summary["components"]
    for name, axes in comps.items():
        if {"x", "y", "z"} <= axes.keys():
            xy = (axes["x"]["jitter_over_range"] + axes["y"]["jitter_over_range"]) / 2
            print(f"{name:11s} z/xy jitter-over-range = {axes['z']['jitter_over_range'] / xy:5.1f}x   "
                  f"hf z={axes['z']['hf_ratio']:.2f} x={axes['x']['hf_ratio']:.2f} y={axes['y']['hf_ratio']:.2f}")
    print("hand z/xy by speed:", summary["hand_z_over_xy_by_speed_tertile"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
