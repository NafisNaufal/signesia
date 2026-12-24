"""Label-free depth evaluation by bone-length consistency (RQ4, 1,033-clip dictionary).

A bone's true length is constant within a clip. In 2D it varies with foreshortening (a limb
pointing at the camera looks short); if z is correct, adding it should make 3D bone lengths
MORE constant than 2D ones, and if z is wrong, LESS constant. For each bone and clip we take
the coefficient of variation (CV = std / mean) of its length over frames where both endpoints
are detected, and compare 2D with 3D. Scanning a scale factor alpha on z (z' = alpha * z)
shows which depth scale makes bones most rigid: alpha* ~ 1 means MediaPipe's documented
"z on roughly the same scale as x" holds; alpha* << 1 means depth is inflated.

Depth sources: image landmarks with z * width (x, y in pixels), and MediaPipe pose-WORLD
landmarks (metric, hip-centred; the thesis multiplied their x, y by W, H, undone here).

    python -m bisindo_depth.bone_consistency data/pose_original --out results/bone_consistency.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bisindo_reproduction.pose_io import Pose

# Raw 576 layout offsets.
_POSE, _LH, _RH, _WORLD = 0, 501, 522, 543
_ARM = [(11, 13), (13, 15), (12, 14), (14, 16)]  # upper arm, forearm (left, right)
_HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
GROUPS = {
    "arm_image": [(a, b) for a, b in _ARM],
    "arm_world": [(_WORLD + a, _WORLD + b) for a, b in _ARM],
    "hand_left": [(_LH + a, _LH + b) for a, b in _HAND],
    "hand_right": [(_RH + a, _RH + b) for a, b in _HAND],
}
ALPHAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0]
MIN_FRAMES = 5


def _coords(pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(pose.body.data.data)[:, 0].astype(np.float64).copy()
    w, h = float(pose.header.dimensions.width), float(pose.header.dimensions.height)
    d[:, :_WORLD, 2] *= w  # image z -> pixel-like units (x scale)
    d[:, _WORLD:, 0] /= w  # undo the thesis's x * W on metric world landmarks
    d[:, _WORLD:, 1] /= h
    return d, pose.body.confidence[:, 0]


def _detected(conf: np.ndarray, i: int) -> np.ndarray:
    return conf[:, i] > (0.5 if i < 33 or i >= _WORLD else 0.0)


def bone_cvs(d: np.ndarray, conf: np.ndarray, bones: list[tuple[int, int]], alpha: float) -> list[float]:
    out = []
    for a, b in bones:
        ok = _detected(conf, a) & _detected(conf, b)
        if ok.sum() < MIN_FRAMES:
            continue
        diff = d[ok, a] - d[ok, b]
        length = np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2 + (alpha * diff[:, 2]) ** 2)
        if length.mean() > 1e-9:
            out.append(float(length.std() / length.mean()))
    return out


def analyse(pose_dir: str | Path) -> dict:
    files = sorted(Path(pose_dir).rglob("*.pose"))
    per_group = {g: {a: [] for a in ALPHAS} for g in GROUPS}
    best_alpha_clip = {g: [] for g in GROUPS}
    for path in files:
        d, conf = _coords(Pose.from_file(str(path)))
        for g, bones in GROUPS.items():
            curve = {}
            for a in ALPHAS:
                cvs = bone_cvs(d, conf, bones, a)
                if cvs:
                    per_group[g][a].extend(cvs)
                    curve[a] = float(np.median(cvs))
            if len(curve) == len(ALPHAS):
                best_alpha_clip[g].append(min(curve, key=curve.get))
    result = {"files": len(files), "groups": {}}
    for g in GROUPS:
        med = {str(a): float(np.median(v)) for a, v in per_group[g].items() if v}
        if not med:
            continue
        cv2d, cv3d = med["0.0"], med["1.0"]
        best = min(med, key=med.get)
        world = g.endswith("_world")
        result["groups"][g] = {
            "median_cv_by_alpha": med,
            "cv_2d": cv2d,
            "cv_3d_alpha1": cv3d,
            "change_3d_vs_2d_pct": 100 * (cv3d - cv2d) / cv2d,
            "best_alpha": float(best),
            "best_cv": med[best],
            "per_clip_best_alpha_median": float(np.median(best_alpha_clip[g])) if best_alpha_clip[g] else None,
            "n_bone_clips": len(per_group[g][0.0]),
            "depth_source": "pose-world (metric)" if world else "image z x width",
        }
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pose_dir")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    result = analyse(a.pose_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    for g, r in result["groups"].items():
        print(f"{g:11s} CV 2D={r['cv_2d']:.3f} 3D={r['cv_3d_alpha1']:.3f} ({r['change_3d_vs_2d_pct']:+.0f}%) "
              f"best alpha={r['best_alpha']:g} (CV {r['best_cv']:.3f}; per-clip median {r['per_clip_best_alpha_median']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
