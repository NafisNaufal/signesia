"""Choose ASL Citizen clips for pretraining.

* ``matched``: size-matched control for the BISINDO dictionary — N glosses (default 1,033),
  exactly one clip each, drawn with a fixed seed from the official train split.
* ``full``: every clip of the official train split.

Writes a video list (paths relative to the ASL Citizen root, for ``bisindo-extract --list``)
and a JSON list of clip_ids (for ``bisindo_depth.train pretrain --subset``).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def read_split(root: Path, split: str) -> list[dict]:
    with (root / "splits" / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def select(rows: list[dict], mode: str, n_glosses: int, seed: int) -> list[dict]:
    if mode == "full":
        return sorted(rows, key=lambda r: r["Video file"])
    by_gloss = defaultdict(list)
    for r in rows:
        by_gloss[r["Gloss"].strip().lower()].append(r)
    rng = random.Random(seed)
    glosses = sorted(by_gloss)
    if n_glosses > len(glosses):
        raise SystemExit(f"only {len(glosses)} glosses available")
    chosen = rng.sample(glosses, n_glosses)
    picks = [rng.choice(sorted(by_gloss[g], key=lambda r: r["Video file"])) for g in sorted(chosen)]
    return sorted(picks, key=lambda r: r["Video file"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("root", help="ASL Citizen root containing splits/ and videos/")
    p.add_argument("mode", choices=["matched", "full"])
    p.add_argument("out_prefix")
    p.add_argument("--split", default="train")
    p.add_argument("--n-glosses", type=int, default=1033)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    root = Path(a.root)
    picks = select(read_split(root, a.split), a.mode, a.n_glosses, a.seed)
    video_dir = "videos"
    out = Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".videos.txt").write_text("\n".join(f"{video_dir}/{r['Video file']}" for r in picks) + "\n")
    out.with_suffix(".clips.json").write_text(json.dumps([Path(r["Video file"]).stem for r in picks]))
    signers = {r["Participant ID"] for r in picks}
    print(json.dumps({"mode": a.mode, "clips": len(picks), "glosses": len({r['Gloss'].lower() for r in picks}),
                      "signers": len(signers)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
