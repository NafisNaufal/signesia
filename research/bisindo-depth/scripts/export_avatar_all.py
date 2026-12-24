"""Export every dictionary clip for the Blender mannequin, plus dictionary-wide bone lengths.

    uv run --with matplotlib python scripts/export_avatar_all.py ../../../data/pose_original runs/avatar/npz --workers 10

Per clip ``<clip>.npz`` (x, y, raw, rep, fps; shoulder widths, NaN where a point was not detected) and, in the
output folder, ``proportions.json``: the median over clips of each rig bone's length measured on the *repaired*
skeleton, which both characters of a render use. Deterministic order, skips clips already exported.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from avatar_rig import S, length_pairs  # noqa: E402
from render_depth_video import views  # noqa: E402
from bisindo_reproduction.pose_io import Pose  # noqa: E402


def one(args):
    src, out = args
    out = Path(out)
    if out.exists():
        return str(src), None, "skipped"
    try:
        x, y, _thesis, raw, rep = views(str(src))
        fps = Pose.from_file(str(src)).body.fps
        pos = np.stack([x, rep, y], axis=-1)  # blender-style (x, depth, up)
        mid = (pos[:, 11] + pos[:, 12]) / 2
        pos = np.concatenate([pos, mid[:, None]], axis=1)
        lengths = {}
        for key, pairs in length_pairs().items():
            d = np.concatenate([np.linalg.norm(pos[:, a] - pos[:, b], axis=-1) for a, b in pairs])
            lengths[key] = float(np.nanmedian(d)) if np.isfinite(d).any() else None
        np.savez_compressed(out, x=x.astype(np.float32), y=y.astype(np.float32), raw=raw.astype(np.float32),
                            rep=rep.astype(np.float32), fps=np.float32(fps))
        return str(src), lengths, "ok"
    except Exception as exc:  # noqa: BLE001 - logged, never silently repaired
        return str(src), None, f"FAILED {type(exc).__name__}: {exc}"


def main(src: str, out: str, workers: int) -> int:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(src).glob("*.pose"))
    jobs = [(f, out_dir / f"{f.stem}.npz") for f in files]
    lengths: dict[str, list[float]] = {}
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        for i, (name, ls, status) in enumerate(pool.map(one, jobs, chunksize=4)):
            if status.startswith("FAILED"):
                failed += 1
                print(name, status, flush=True)
            for k, v in (ls or {}).items():
                if v is not None:
                    lengths.setdefault(k, []).append(v)
            if i % 100 == 0:
                print(i, "/", len(jobs), flush=True)
    prop_path = out_dir / "proportions.json"
    if lengths:  # a resumed run only sees newly exported clips, so keep the first full result
        props = {k: float(np.median(v)) for k, v in lengths.items()}
        if not prop_path.exists() or len(next(iter(lengths.values()))) > len(files) * 0.5:
            prop_path.write_text(json.dumps({"unit": "shoulder_widths", "clips": len(next(iter(lengths.values()))),
                                             "lengths": props}, indent=1) + "\n")
    print(json.dumps({"clips": len(files), "failed": failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    raise SystemExit(main(sys.argv[1], sys.argv[2], workers))
