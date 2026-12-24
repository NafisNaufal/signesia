"""Build and load compact feature caches (one ``.npz`` per source x feature config).

Layout: ``coords`` (sum_T, P, C) float16 with C = 2 (x, y) or 3 (x, y, z), ``conf`` (sum_T, P) float16, ``offsets`` (N+1,) int64,
plus a JSON sidecar with the clip metadata in the same order. Failed clips are logged in
the sidecar and excluded, never silently repaired.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .features import FeatureConfig, pose_file_to_features
from .indexes import asl_citizen_index, dictionary_index, wl_bisindo_index


def _one(args: tuple[str, FeatureConfig]):
    path, config = args
    try:
        xy, conf = pose_file_to_features(path, config)
        return xy.astype(np.float16), conf.astype(np.float16), None
    except Exception as exc:  # noqa: BLE001
        return None, None, str(exc)


def build_cache(rows: list[dict], config: FeatureConfig, out_path: str | Path, workers: int = 8) -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xs, cs, kept, failed = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(_one, [(r["pose_path"], config) for r in rows], chunksize=8)
        for row, (xy, conf, error) in tqdm(zip(rows, results), total=len(rows), desc=out_path.stem):
            if error is not None or xy.shape[0] == 0:
                failed.append({**row, "error": error or "empty"})
                continue
            xs.append(xy)
            cs.append(conf)
            kept.append(row)
    offsets = np.concatenate([[0], np.cumsum([x.shape[0] for x in xs])]).astype(np.int64)
    np.savez(out_path, coords=np.concatenate(xs), conf=np.concatenate(cs), offsets=offsets)
    meta = {"config": {"point_set": config.point_set, "interpolate": config.interpolate,
                       "depth": config.depth, "norm_scale": config.norm_scale},
            "clips": kept, "failed": failed}
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return {"cache": str(out_path), "clips": len(kept), "failed": len(failed), "frames": int(offsets[-1])}


@dataclass
class ClipCache:
    coords: np.ndarray
    conf: np.ndarray
    offsets: np.ndarray
    clips: list[dict]

    @classmethod
    def load(cls, path: str | Path) -> "ClipCache":
        path = Path(path)
        arrays = np.load(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        coords = arrays["coords"] if "coords" in arrays.files else arrays["xy"]
        return cls(coords, arrays["conf"], arrays["offsets"], meta["clips"])

    def __len__(self) -> int:
        return len(self.clips)

    @property
    def num_points(self) -> int:
        return self.coords.shape[1]

    @property
    def channels(self) -> int:
        return self.coords.shape[2]

    def clip(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.coords[a:b].astype(np.float32), self.conf[a:b].astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build a feature cache for one source")
    p.add_argument("source", choices=["wl_bisindo", "dictionary", "asl_citizen"])
    p.add_argument("pose_dir")
    p.add_argument("out")
    p.add_argument("--point-set", default="body_hands")
    p.add_argument("--interpolate", action="store_true")
    p.add_argument("--depth", default="none", choices=["none", "thesis", "scaled", "anchored", "handlocal", "calibrated", "world"])
    p.add_argument("--norm-scale", default="xyz", choices=["xyz", "xy"])
    p.add_argument("--asl-root", default=None, help="ASL Citizen root (contains splits/)")
    p.add_argument("--asl-split", default="train")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--clips", default=None, help="JSON list of clip_ids to keep")
    a = p.parse_args(argv)
    if a.source == "wl_bisindo":
        rows = wl_bisindo_index(a.pose_dir)
    elif a.source == "dictionary":
        rows = dictionary_index(a.pose_dir)
    else:
        rows = asl_citizen_index(a.asl_root, a.pose_dir, a.asl_split)
    if a.clips:  # restrict to a selection written by bisindo_depth.select_asl
        keep = set(json.loads(Path(a.clips).read_text()))
        rows = [r for r in rows if r["clip_id"] in keep]
    config = FeatureConfig(point_set=a.point_set, interpolate=a.interpolate, depth=a.depth, norm_scale=a.norm_scale)
    print(json.dumps(build_cache(rows, config, a.out, a.workers)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
