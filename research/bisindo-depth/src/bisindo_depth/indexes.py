"""Deterministic clip indexes for each data source.

Each index is a list of dicts with at least: ``clip_id``, ``pose_path``, ``gloss``, ``signer``.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

# WL-BISINDO label order from the dataset README (label 0 = Air ... label 31 = Malam).
WL_BISINDO_GLOSSES = (
    "air", "belajar", "cari", "hari", "ingat", "lagi", "maaf", "makan", "motor", "saya",
    "terima kasih", "tuli", "apa", "siapa", "kapan", "di mana", "mengapa", "bagaimana",
    "merah", "kuning", "hijau", "hitam", "dengar", "berangkat", "datang", "teman",
    "keluarga", "rumah", "pagi", "siang", "sore", "malam",
)
_WL_NAME = re.compile(r"signer(\d+)_label(\d+)_sample(\d+)$")


def wl_bisindo_index(pose_dir: str | Path) -> list[dict]:
    rows = []
    for path in sorted(Path(pose_dir).rglob("*.pose")):
        match = _WL_NAME.match(path.stem)
        if not match:
            raise ValueError(f"Unexpected WL-BISINDO file name: {path.name}")
        signer, label, sample = (int(g) for g in match.groups())
        rows.append({
            "clip_id": path.stem,
            "pose_path": str(path),
            "gloss": WL_BISINDO_GLOSSES[label],
            "label": label,
            "signer": f"banten{signer}",
            "sample": sample,
        })
    return rows


def dictionary_index(pose_dir: str | Path) -> list[dict]:
    """Single-signer 1,033-gloss BISINDO dictionary (Malang); one clip per gloss."""

    return [
        {"clip_id": p.stem, "pose_path": str(p), "gloss": p.stem.replace("_", " ").lower(), "signer": "malang0"}
        for p in sorted(Path(pose_dir).glob("*.pose"))
    ]


def asl_citizen_index(root: str | Path, pose_dir: str | Path, split: str = "train") -> list[dict]:
    """ASL Citizen clips of one official split, mapped to extracted ``.pose`` files."""

    root, pose_dir = Path(root), Path(pose_dir)
    rows = []
    with (root / "splits" / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            video = record["Video file"]
            rows.append({
                "clip_id": Path(video).stem,
                # bisindo-extract mirrors the input tree (ASL Citizen keeps clips in videos/).
                "pose_path": str((pose_dir / "videos" / video).with_suffix(".pose")),
                "gloss": record["Gloss"].strip().lower(),
                "signer": f"asl{record['Participant ID'].strip()}",
            })
    return sorted(rows, key=lambda r: r["clip_id"])
