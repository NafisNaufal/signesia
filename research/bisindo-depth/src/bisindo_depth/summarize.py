"""Aggregate grid results per (variant, arm, k): mean/std/median over held-out signers x seeds,
per-signer means, and paired Wilcoxon tests against a reference ``variant/arm`` at the same k."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def load(root: str | Path) -> list[dict]:
    rows = []
    for path in sorted(Path(root).glob("*/*/k*/*.json")):
        r = json.loads(path.read_text())
        rows.append({"variant": path.parts[-4], "arm": path.parts[-3], "k": r["k"], "signer": r["test_signer"],
                     "seed": r["seed"], "top1": r["top1"], "top5": r["top5"]})
    return rows


def summarize(rows: list[dict], reference: str) -> dict:
    ref_variant, ref_arm = reference.split("/")
    by = defaultdict(list)
    for r in rows:
        by[(r["variant"], r["arm"], r["k"])].append(r)
    out = {}
    for (variant, arm, k), rs in sorted(by.items()):
        acc = np.array([r["top1"] for r in rs])
        per_signer = defaultdict(list)
        for r in rs:
            per_signer[r["signer"]].append(r["top1"])
        entry = {"n": len(rs), "top1_mean": float(acc.mean()),
                 "top1_std": float(acc.std(ddof=1)) if len(rs) > 1 else 0.0,
                 "top1_median": float(np.median(acc)), "top5_mean": float(np.mean([r["top5"] for r in rs])),
                 "per_signer": {s: float(np.mean(v)) for s, v in sorted(per_signer.items())}}
        ref = {(r["signer"], r["seed"]): r["top1"] for r in by.get((ref_variant, ref_arm, k), [])}
        pairs = [(r["top1"], ref[(r["signer"], r["seed"])]) for r in rs if (r["signer"], r["seed"]) in ref]
        if (variant, arm) != (ref_variant, ref_arm) and len(pairs) >= 5:
            diff = np.array([x - y for x, y in pairs])
            entry["vs_reference"] = {"reference": reference, "pairs": len(pairs), "mean_diff": float(diff.mean()),
                                     "wilcoxon_p": float(wilcoxon(diff).pvalue) if np.any(diff) else 1.0}
        out[f"{variant}|{arm}|k{k}"] = entry
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("root")
    p.add_argument("--reference", default="D0/scratch", help="variant/arm to compare against")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    result = summarize(load(a.root), a.reference)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    for key, e in result.items():
        extra = ""
        if "vs_reference" in e:
            extra = f"  diff={e['vs_reference']['mean_diff']:+.3f} p={e['vs_reference']['wilcoxon_p']:.3g}"
        print(f"{key:34s} n={e['n']:2d} top1={e['top1_mean']:.3f}+-{e['top1_std']:.3f} "
              f"med={e['top1_median']:.3f}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
