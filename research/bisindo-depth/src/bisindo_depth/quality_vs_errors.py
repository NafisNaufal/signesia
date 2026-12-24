"""RQ3: do clip-level skeleton quality metrics predict recognition errors?

Quality per WL-BISINDO clip is computed on the raw MediaPipe pose with the thesis's own
evaluator (``bisindo_reproduction.evaluation.evaluate_pose_file``: completeness rate, temporal
consistency loss, mean velocity, mean / p95 acceleration as jitter), plus missing-hand
fractions and, if available, the depth-noise score from ``bisindo_depth.z_audit``.
Errors come from saved fine-tuning predictions (each clip is a test clip in exactly one
held-out-signer fold; its error rate is averaged over seeds).

Reported per metric: Spearman rho with the clip error rate, pooled and within signer (mean of
per-signer rhos, so signer identity cannot drive the association), and the AUC for flagging
"hard" clips (error rate >= 0.5), oriented so AUC >= 0.5.

    python -m bisindo_depth.quality_vs_errors POSE_DIR runs/finetune/D0/scratch/k0 --out q.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from bisindo_reproduction.evaluation.evaluate import evaluate_pose_file
from bisindo_reproduction.pose_io import Pose

METRICS = ["completeness_rate", "temporal_consistency_loss", "mean_velocity", "mean_acceleration",
           "p95_acceleration", "left_hand_missing", "right_hand_missing", "any_hand_missing", "hand_z_over_xy"]


def clip_quality(path: Path) -> dict:
    q = evaluate_pose_file(path)
    conf = Pose.from_file(str(path)).body.confidence[:, 0]
    left, right = conf[:, 501] == 0, conf[:, 522] == 0
    q.update(left_hand_missing=float(left.mean()), right_hand_missing=float(right.mean()),
             any_hand_missing=float((left | right).mean()))
    return q


def clip_errors(pred_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(lambda: {"n": 0, "wrong": 0, "signer": None})
    for f in sorted(pred_dir.glob("*.json")):
        r = json.loads(f.read_text())
        for p in r["predictions"]:
            e = out[p["clip_id"]]
            e["n"] += 1
            e["wrong"] += int(p["pred"] != p["label"])
            e["signer"] = r["test_signer"]
    return {k: {**v, "error_rate": v["wrong"] / v["n"]} for k, v in out.items()}


def analyse(rows: list[dict]) -> dict:
    res = {}
    err = np.array([r["error_rate"] for r in rows])
    hard = err >= 0.5
    for m in METRICS:
        vals = np.array([r.get(m, np.nan) for r in rows], dtype=float)
        ok = np.isfinite(vals)
        if ok.sum() < 20 or np.nanstd(vals) == 0:
            continue
        rho, p = spearmanr(vals[ok], err[ok])
        within = []
        for s in sorted({r["signer"] for r in rows}):
            idx = np.array([r["signer"] == s for r in rows]) & ok
            if idx.sum() >= 20 and np.std(vals[idx]) > 0 and np.std(err[idx]) > 0:
                within.append(spearmanr(vals[idx], err[idx])[0])
        auc = roc_auc_score(hard[ok], vals[ok]) if 0 < hard[ok].sum() < ok.sum() else float("nan")
        res[m] = {"spearman_rho": float(rho), "p": float(p), "within_signer_rho_mean": float(np.mean(within)) if within else None,
                  "auc_hard": float(max(auc, 1 - auc)), "higher_means_harder": bool(auc >= 0.5), "n": int(ok.sum())}
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pose_dir")
    p.add_argument("pred_dir")
    p.add_argument("--z-clips", default=None, help="z_audit per-clip CSV (adds hand_z_over_xy)")
    p.add_argument("--out", required=True)
    p.add_argument("--csv", default=None)
    a = p.parse_args(argv)
    errors = clip_errors(Path(a.pred_dir))
    znoise = {}
    if a.z_clips and Path(a.z_clips).exists():
        with open(a.z_clips) as stream:
            znoise = {r["clip_id"]: float(r["hand_z_over_xy"]) for r in csv.DictReader(stream)}
    rows = []
    for clip, e in sorted(errors.items()):
        path = next(Path(a.pose_dir).rglob(f"{clip}.pose"), None)
        if path is None:
            continue
        q = clip_quality(path)
        if "error" in q:
            continue
        rows.append({"clip_id": clip, "signer": e["signer"], "error_rate": e["error_rate"], "seeds": e["n"],
                     **{m: q.get(m) for m in METRICS if m != "hand_z_over_xy"},
                     "hand_z_over_xy": znoise.get(clip, np.nan)})
    result = {"clips": len(rows), "hard_clips": int(sum(r["error_rate"] >= 0.5 for r in rows)),
              "mean_error": float(np.mean([r["error_rate"] for r in rows])), "metrics": analyse(rows)}
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    if a.csv:
        with open(a.csv, "w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps({k: v for k, v in result.items() if k != "metrics"}))
    for m, r in result["metrics"].items():
        print(f"{m:26s} rho={r['spearman_rho']:+.3f} (p={r['p']:.2g}) within-signer={r['within_signer_rho_mean'] if r['within_signer_rho_mean'] is None else round(r['within_signer_rho_mean'], 3)} AUC={r['auc_hard']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
