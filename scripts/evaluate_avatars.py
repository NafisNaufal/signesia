#!/usr/bin/env python3
"""Evaluate 3D BISINDO avatar fidelity across all 1,033 clips.

Computes Part B paper metrics via MediaPipe Holistic 0.10.21 + FaceLandmarker
cycle-consistency (using the exact same depth-restoration pipeline as the source
poses in ``data/pose_processed_depth``):

  1. Avatar Parseability (CR_avatar vs CR_real, before interpolation)
  2. Joint-Angle MAE (deg): 4 arm joints + 30 finger joints (proportion-invariant)
  3. Palm-Normal Angular Error (deg) & Cosine Similarity (L/R hands)
  4. ARKit Blendshape Pearson r & MAE (51 mapped ARKit channels)
  5. Avatar-to-Real Gloss Retrieval (R@1, R@5, R@10, MRR over all clips,
     resampled to fixed L=64 frames so clip duration cannot leak identity)

Resumable: caches per-clip extracted arrays under ``data/avatar_eval_cache/`` so
re-runs skip already-extracted clips and recompute aggregate metrics in seconds.

Usage:
    uv run python scripts/evaluate_avatars.py --limit 5
    uv run python scripts/evaluate_avatars.py --workers 8
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Silence noisy absl/mediapipe stderr logs in worker processes
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_SRC = REPO_ROOT / "research" / "bisindo-depth" / "src"
if str(RESEARCH_SRC) not in sys.path:
    sys.path.insert(0, str(RESEARCH_SRC))

from bisindo_reproduction.extraction.holistic import extract_video  # noqa: E402
from bisindo_reproduction.pose_io import Pose  # noqa: E402
from bisindo_reproduction.processing.normalization import normalize_pose  # noqa: E402
from bisindo_reproduction.processing.reduction import reduce_holistic  # noqa: E402
from bisindo_depth.depth_repair import reconstruct  # noqa: E402


def _gaussian_1d_constant(arr: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Pure-NumPy equivalent of scipy.ndimage.gaussian_filter1d(..., axis=0, mode='constant')."""
    radius = int(4.0 * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(arr, ((radius, radius), (0, 0)), mode="constant", constant_values=0.0)
    out = np.zeros_like(arr, dtype=np.float64)
    for i, w in enumerate(k):
        out += w * padded[i : i + arr.shape[0]]
    return out


def _repair_pose_numpy(pose: Pose, sigma: float = 2.0) -> Pose:
    """Exact equivalent of bisindo_depth.export_repaired.repair_pose without scipy import."""
    data, conf = pose.body.data.data, pose.body.confidence
    w, h = float(pose.header.dimensions.width), float(pose.header.dimensions.height)
    rec = reconstruct(data[:, 0], conf[:, 0], w, h, "world")
    mask = np.zeros((conf.shape[0], 543), dtype=bool)
    mask[:, :33] = conf[:, 0, :33] > 0.5
    mask[:, 33:543] = conf[:, 0, 33:543] > 0.0
    m = mask.astype(np.float64)
    vals = rec[:, :543, 2]
    num = _gaussian_1d_constant(vals * m, sigma)
    den = _gaussian_1d_constant(m, sigma)
    sm = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
    data[:, 0, :543, 2] = np.where(mask, sm, 0.0).astype(np.float32)
    return pose

# Reduced 178-point layout offsets (Skripsi.pdf Tabel 5.30):
#   0..7   : POSE_LANDMARK (8):
#            0=L_SH, 1=R_SH, 2=L_ELB, 3=R_ELB, 4=L_WRI, 5=R_WRI, 6=L_HIP, 7=R_HIP
#   8..135 : FACE_LANDMARKS (128)
# 136..156 : LEFT_HAND_LANDMARKS (21)
# 157..177 : RIGHT_HAND_LANDMARKS (21)
IDX_L_SH, IDX_R_SH = 0, 1
IDX_L_ELB, IDX_R_ELB = 2, 3
IDX_L_WRI, IDX_R_WRI = 4, 5
OFF_FACE = 8
OFF_LH = 136
OFF_RH = 157

# 4 Arm angle triplets (a, vertex, c)
ARM_TRIPLETS = (
    ("left_elbow", IDX_L_SH, IDX_L_ELB, IDX_L_WRI),
    ("right_elbow", IDX_R_SH, IDX_R_ELB, IDX_R_WRI),
    ("left_shoulder", IDX_R_SH, IDX_L_SH, IDX_L_ELB),
    ("right_shoulder", IDX_L_SH, IDX_R_SH, IDX_R_ELB),
)

# 15 Finger joint angle triplets per hand (3 phalangeal joints x 5 fingers = 15)
# Local hand indices: 0=WRIST; thumb=1..4; index=5..8; middle=9..12; ring=13..16; pinky=17..20
FINGER_LOCAL_TRIPLETS = tuple(
    (a, b, c)
    for base in (1, 5, 9, 13, 17)
    for (a, b, c) in ((0, base, base + 1), (base, base + 1, base + 2), (base + 1, base + 2, base + 3))
)

# 20 Finger bone pairs per hand (for unit bone-direction features in retrieval)
FINGER_LOCAL_BONES = tuple(
    (a, b)
    for base in (1, 5, 9, 13, 17)
    for (a, b) in ((0, base), (base, base + 1), (base + 1, base + 2), (base + 2, base + 3))
)

# 4 Arm bone pairs
ARM_BONES = (
    (IDX_L_SH, IDX_L_ELB),
    (IDX_L_ELB, IDX_L_WRI),
    (IDX_R_SH, IDX_R_ELB),
    (IDX_R_ELB, IDX_R_WRI),
)

# Fixed head crop for 1920x1080 Rocketbox Male_Adult_02 front renders
AVATAR_HEAD_CROP = (0, 520, 620, 1300)  # y0, y1, x0, x1
SEQ_LEN = 64


def _extract_blendshapes(
    video_path: Path,
    model_path: Path,
    crop_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract 51 ARKit blendshapes (excluding _neutral) per frame.

    Returns (scores[T, 51], detected[T], names[51]).
    """
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1,
    )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    fl = vision.FaceLandmarker.create_from_options(opts)
    names: list[str] = []
    rows: list[np.ndarray] = []
    det: list[bool] = []
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if crop_box is not None:
                y0, y1, x0, x1 = crop_box
                frame = frame[y0:y1, x0:x1]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(round(frame_idx * 1000.0 / fps))
            res = fl.detect_for_video(mp_img, ts_ms)
            if res.face_blendshapes:
                cats = [c for c in res.face_blendshapes[0] if c.category_name != "_neutral"]
                if not names:
                    names = [c.category_name for c in cats]
                rows.append(np.array([c.score for c in cats], dtype=np.float32))
                det.append(True)
            else:
                rows.append(np.full(51, np.nan, dtype=np.float32))
                det.append(False)
            frame_idx += 1
    finally:
        cap.release()
        fl.close()
    arr = np.stack(rows, axis=0) if rows else np.zeros((0, 51), dtype=np.float32)
    return arr, np.array(det, dtype=bool), names


def _raw_cr_from_576(conf_576: np.ndarray) -> dict[str, float]:
    """Compute raw detection completeness rates on 576-point Holistic confidence."""
    # 0..32 body, 33..500 face, 501..521 LH, 522..542 RH
    body = float(np.mean(conf_576[:, :33] > 0))
    face = float(np.mean(conf_576[:, 33:501] > 0))
    lh = float(np.mean(conf_576[:, 501:522] > 0))
    rh = float(np.mean(conf_576[:, 522:543] > 0))
    overall = float(np.mean(conf_576[:, :543] > 0))
    return {"overall": overall, "body": body, "face": face, "lh": lh, "rh": rh}


def _extract_one_clip(args_tuple: tuple[str, str, str, str, str, str]) -> dict[str, Any]:
    """Worker: extract avatar Holistic + repaired 178-pt pose + real & avatar ARKit blendshapes."""
    stem, real_vid_s, avatar_vid_s, real_orig_s, cache_file_s, model_s = args_tuple
    cache_file = Path(cache_file_s)
    if cache_file.exists() and cache_file.stat().st_size > 1024:
        return {"stem": stem, "cached": True, "ok": True}

    try:
        # 1. Extract avatar raw Holistic 576-pt pose
        av_raw, meta, _ = extract_video(avatar_vid_s, progress=False)
        av_raw_conf = np.asarray(av_raw.body.confidence)[:, 0]  # (T, 576)
        av_cr = _raw_cr_from_576(av_raw_conf)

        # Keep raw reduced confidence BEFORE interpolation so angle metrics only score detected frames
        av_reduced_raw = reduce_holistic(av_raw)
        av_det_178 = (np.asarray(av_reduced_raw.body.confidence)[:, 0] > 0)  # (T, 178)

        # Apply exact same repair_pose -> reduce -> normalize pipeline (pure numpy)
        av_repaired = _repair_pose_numpy(av_raw)
        av_red = reduce_holistic(av_repaired)
        av_norm = normalize_pose(av_red)
        av_xyz_178 = np.asarray(av_norm.body.data.filled(np.nan))[:, 0].astype(np.float32)  # (T, 178, 3)

        # Real raw reduced confidence (from existing data/pose_original)
        real_raw = Pose.from_file(real_orig_s)
        real_raw_conf = np.asarray(real_raw.body.confidence)[:, 0]
        real_cr = _raw_cr_from_576(real_raw_conf)
        real_reduced_raw = reduce_holistic(real_raw)
        real_det_178 = (np.asarray(real_reduced_raw.body.confidence)[:, 0] > 0)

        # 2. Extract 51 ARKit blendshapes for real & avatar videos
        model_path = Path(model_s)
        real_bs, real_bs_det, bs_names = _extract_blendshapes(Path(real_vid_s), model_path, crop_box=None)
        av_bs, av_bs_det, av_names = _extract_blendshapes(Path(avatar_vid_s), model_path, crop_box=AVATAR_HEAD_CROP)
        if not bs_names:
            bs_names = av_names

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            av_xyz_178=av_xyz_178,
            av_det_178=av_det_178,
            real_det_178=real_det_178,
            av_cr=np.array([av_cr["overall"], av_cr["body"], av_cr["face"], av_cr["lh"], av_cr["rh"]], dtype=np.float32),
            real_cr=np.array([real_cr["overall"], real_cr["body"], real_cr["face"], real_cr["lh"], real_cr["rh"]], dtype=np.float32),
            real_bs=real_bs,
            real_bs_det=real_bs_det,
            av_bs=av_bs,
            av_bs_det=av_bs_det,
            bs_names=np.array(bs_names),
        )
        tmp.replace(cache_file)
        return {"stem": stem, "cached": False, "ok": True, "frames": int(av_xyz_178.shape[0])}
    except Exception as exc:
        return {"stem": stem, "cached": False, "ok": False, "error": str(exc)}


def _joint_angles_deg(xyz: np.ndarray, triplets: list[tuple[int, int, int]], use_3d: bool = True) -> np.ndarray:
    """Compute joint angles in degrees for shape (T, 178, 3) -> (T, K)."""
    pts = xyz if use_3d else xyz[..., :2]
    out = np.full((pts.shape[0], len(triplets)), np.nan, dtype=np.float64)
    for k, (a, b, c) in enumerate(triplets):
        v1 = pts[:, a] - pts[:, b]
        v2 = pts[:, c] - pts[:, b]
        n1 = np.linalg.norm(v1, axis=-1)
        n2 = np.linalg.norm(v2, axis=-1)
        denom = n1 * n2
        valid = np.isfinite(denom) & (denom > 1e-8)
        cos = np.full(pts.shape[0], np.nan, dtype=np.float64)
        cos[valid] = np.clip(np.sum(v1[valid] * v2[valid], axis=-1) / denom[valid], -1.0, 1.0)
        out[valid, k] = np.degrees(np.arccos(cos[valid]))
    return out


def _palm_normals(xyz: np.ndarray, hand_offset: int) -> np.ndarray:
    """Compute unit palm normal vectors (T, 3) from WRIST(0), INDEX_MCP(5), PINKY_MCP(17)."""
    w = xyz[:, hand_offset + 0]
    i5 = xyz[:, hand_offset + 5]
    p17 = xyz[:, hand_offset + 17]
    v1 = i5 - w
    v2 = p17 - w
    n = np.cross(v1, v2)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    out = np.full_like(n, np.nan, dtype=np.float64)
    valid = np.isfinite(norm[:, 0]) & (norm[:, 0] > 1e-8)
    out[valid] = n[valid] / norm[valid]
    return out


def _unit_bone_vecs(xyz: np.ndarray, bones: list[tuple[int, int]]) -> np.ndarray:
    """Return unit 3D bone direction vectors (T, B, 3), replacing invalid with 0."""
    out = np.zeros((xyz.shape[0], len(bones), 3), dtype=np.float32)
    for k, (a, b) in enumerate(bones):
        v = xyz[:, b] - xyz[:, a]
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        ok = np.isfinite(n[:, 0]) & (n[:, 0] > 1e-8)
        out[ok, k] = (v[ok] / n[ok]).astype(np.float32)
    return out


def _resample_seq(arr: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Linearly resample (T, D) sequence to fixed (seq_len, D) so length cannot leak."""
    T, D = arr.shape
    if T == 0:
        return np.zeros((seq_len, D), dtype=np.float32)
    if T == 1:
        return np.repeat(arr.astype(np.float32), seq_len, axis=0)
    src_t = np.linspace(0.0, 1.0, T)
    dst_t = np.linspace(0.0, 1.0, seq_len)
    out = np.empty((seq_len, D), dtype=np.float32)
    for d in range(D):
        out[:, d] = np.interp(dst_t, src_t, arr[:, d])
    return out


def _build_retrieval_embeddings(xyz: np.ndarray, det: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build two fixed-length (L=64) L2-normalized descriptors:
      1. kin_only : pure unit bone directions (4 arm + 40 finger) + 2 palm normals
      2. full_phon: kin_only + shoulder-midpoint-relative L/R wrist 3D positions
    Zero clip-length information; zero body-proportion scale leak.
    """
    all_bones = (
        list(ARM_BONES)
        + [(OFF_LH + a, OFF_LH + b) for a, b in FINGER_LOCAL_BONES]
        + [(OFF_RH + a, OFF_RH + b) for a, b in FINGER_LOCAL_BONES]
    )
    bvecs = _unit_bone_vecs(xyz, all_bones)  # (T, 44, 3)
    # Mask undetected hands to zero so hallucinated interpolated hands don't dominate
    lh_ok = np.all(det[:, OFF_LH : OFF_LH + 21], axis=1)
    rh_ok = np.all(det[:, OFF_RH : OFF_RH + 21], axis=1)
    bvecs[~lh_ok, 4:24] = 0.0
    bvecs[~rh_ok, 24:44] = 0.0

    nl = np.nan_to_num(_palm_normals(xyz, OFF_LH), nan=0.0).astype(np.float32)
    nr = np.nan_to_num(_palm_normals(xyz, OFF_RH), nan=0.0).astype(np.float32)
    nl[~lh_ok] = 0.0
    nr[~rh_ok] = 0.0

    kin = np.concatenate([bvecs.reshape(xyz.shape[0], -1), nl, nr], axis=1)  # (T, 138)

    # Shoulder-midpoint relative wrist positions (already shoulder-width normalized)
    sh_mid = 0.5 * (xyz[:, IDX_L_SH] + xyz[:, IDX_R_SH])
    lw = np.nan_to_num(xyz[:, IDX_L_WRI] - sh_mid, nan=0.0).astype(np.float32)
    rw = np.nan_to_num(xyz[:, IDX_R_WRI] - sh_mid, nan=0.0).astype(np.float32)
    # Weight location lightly so it balances the 46 unit vectors
    full = np.concatenate([kin, lw * 2.0, rw * 2.0], axis=1)  # (T, 144)

    def _finalize(seq: np.ndarray) -> np.ndarray:
        vec = _resample_seq(seq, SEQ_LEN).reshape(-1).astype(np.float64)
        norm = np.linalg.norm(vec)
        return (vec / norm).astype(np.float32) if norm > 1e-9 else np.zeros_like(vec, dtype=np.float32)

    return _finalize(kin), _finalize(full)


def _pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan")
    xm = x[mask] - np.mean(x[mask])
    ym = y[mask] - np.mean(y[mask])
    denom = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    if denom < 1e-9:
        return float("nan")
    return float(np.clip(np.dot(xm, ym) / denom, -1.0, 1.0))


def _retrieval_metrics(sim_matrix: np.ndarray) -> dict[str, Any]:
    """Given (N, N) similarity matrix where diagonal is true match, compute R@1/5/10, MRR, ranks."""
    N = sim_matrix.shape[0]
    ranks = np.empty(N, dtype=np.int32)
    for i in range(N):
        diag = sim_matrix[i, i]
        # 1-based rank (strictly greater + 1)
        ranks[i] = int(np.sum(sim_matrix[i] > diag) + 1)
    return {
        "n": int(N),
        "r_at_1": float(np.mean(ranks <= 1)),
        "r_at_5": float(np.mean(ranks <= 5)),
        "r_at_10": float(np.mean(ranks <= 10)),
        "mrr": float(np.mean(1.0 / ranks)),
        "median_rank": float(np.median(ranks)),
        "ranks": ranks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate 3D BISINDO avatars across the corpus")
    ap.add_argument("--real-videos", type=Path, default=REPO_ROOT / "data" / "videos")
    ap.add_argument("--avatar-dir", type=Path, default=REPO_ROOT / "data" / "avatars")
    ap.add_argument("--real-orig-pose", type=Path, default=REPO_ROOT / "data" / "pose_original")
    ap.add_argument("--real-depth-pose", type=Path, default=REPO_ROOT / "data" / "pose_processed_depth")
    ap.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data" / "avatar_eval_cache")
    ap.add_argument("--model", type=Path, default=REPO_ROOT / "data" / "models" / "face_landmarker.task")
    ap.add_argument("--out-summary", type=Path, default=REPO_ROOT / "results" / "avatar_eval_summary.json")
    ap.add_argument("--out-csv", type=Path, default=REPO_ROOT / "results" / "avatar_eval_per_clip.csv")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="If >0, run only first N clips (for smoke tests)")
    ap.add_argument("--stems", type=str, default="", help="Comma-separated stems to run instead of full corpus")
    args = ap.parse_args()

    all_stems = sorted(p.stem for p in args.real_videos.glob("*.mp4"))
    if args.stems:
        wanted = [s.strip() for s in args.stems.split(",") if s.strip()]
        stems = [s for s in wanted if s in set(all_stems)]
    elif args.limit > 0:
        stems = all_stems[: args.limit]
    else:
        stems = all_stems

    print(f"Stage 1/2: Extracting avatar poses & ARKit blendshapes for {len(stems)} clips ({args.workers} workers)...")
    t0 = time.time()
    tasks = [
        (
            s,
            str(args.real_videos / f"{s}.mp4"),
            str(args.avatar_dir / f"{s}_front.mp4"),
            str(args.real_orig_pose / f"{s}.pose"),
            str(args.cache_dir / f"{s}.npz"),
            str(args.model),
        )
        for s in stems
    ]

    failed = []
    done = 0
    cached_n = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_extract_one_clip, tasks, chunksize=2):
            done += 1
            if not res["ok"]:
                failed.append(res)
            elif res.get("cached"):
                cached_n += 1
            if done % 50 == 0 or done == len(stems):
                el = time.time() - t0
                rate = done / max(el, 1e-6)
                eta = (len(stems) - done) / max(rate, 1e-6)
                print(f"  [{done}/{len(stems)}] cached={cached_n} failed={len(failed)} elapsed={el:.1f}s eta={eta:.1f}s", flush=True)

    if failed:
        print(f"WARNING: {len(failed)} clips failed extraction: {failed[:5]}")

    # Stage 2: Score all successfully cached clips
    print("Stage 2/2: Computing Joint-Angle MAE, Palm-Normal Error, ARKit Pearson r, and Gloss Retrieval...")
    arm_triplets_idx = [(a, b, c) for _, a, b, c in ARM_TRIPLETS]
    lh_triplets_idx = [(OFF_LH + a, OFF_LH + b, OFF_LH + c) for a, b, c in FINGER_LOCAL_TRIPLETS]
    rh_triplets_idx = [(OFF_RH + a, OFF_RH + b, OFF_RH + c) for a, b, c in FINGER_LOCAL_TRIPLETS]
    finger_triplets_idx = lh_triplets_idx + rh_triplets_idx

    rows: list[dict[str, Any]] = []
    real_kin_embs, av_kin_embs = [], []
    real_full_embs, av_full_embs = [], []
    pooled_real_bs, pooled_av_bs = [], []
    bs_names_ref: list[str] = []

    for s in stems:
        cpath = args.cache_dir / f"{s}.npz"
        if not cpath.exists():
            continue
        z = np.load(cpath, allow_pickle=False)
        av_xyz = z["av_xyz_178"].astype(np.float64)
        av_det = z["av_det_178"].astype(bool)
        real_det = z["real_det_178"].astype(bool)
        av_cr = z["av_cr"].astype(np.float64)
        real_cr = z["real_cr"].astype(np.float64)
        real_bs = z["real_bs"].astype(np.float64)
        real_bs_det = z["real_bs_det"].astype(bool)
        av_bs = z["av_bs"].astype(np.float64)
        av_bs_det = z["av_bs_det"].astype(bool)
        if not bs_names_ref and len(z["bs_names"]) == 51:
            bs_names_ref = [str(x) for x in z["bs_names"]]

        real_pose = Pose.from_file(str(args.real_depth_pose / f"{s}.pose"))
        real_xyz = np.asarray(real_pose.body.data.filled(np.nan))[:, 0].astype(np.float64)

        T = min(real_xyz.shape[0], av_xyz.shape[0])
        real_xyz, av_xyz = real_xyz[:T], av_xyz[:T]
        real_det, av_det = real_det[:T], av_det[:T]

        # --- B1: Joint-Angle MAE (3D & 2D) ---
        both_det = real_det & av_det

        def _masked_angle_mae(triplets: list[tuple[int, int, int]], use_3d: bool) -> float:
            ra = _joint_angles_deg(real_xyz, triplets, use_3d=use_3d)
            aa = _joint_angles_deg(av_xyz, triplets, use_3d=use_3d)
            mask = np.ones_like(ra, dtype=bool)
            for k, (a, b, c) in enumerate(triplets):
                mask[:, k] = both_det[:, a] & both_det[:, b] & both_det[:, c] & np.isfinite(ra[:, k]) & np.isfinite(aa[:, k])
            if not np.any(mask):
                return float("nan")
            return float(np.mean(np.abs(ra[mask] - aa[mask])))

        arm_mae_3d = _masked_angle_mae(arm_triplets_idx, use_3d=True)
        finger_mae_3d = _masked_angle_mae(finger_triplets_idx, use_3d=True)
        all34_mae_3d = _masked_angle_mae(arm_triplets_idx + finger_triplets_idx, use_3d=True)
        arm_mae_2d = _masked_angle_mae(arm_triplets_idx, use_3d=False)
        finger_mae_2d = _masked_angle_mae(finger_triplets_idx, use_3d=False)

        # --- B2: Palm-Normal Angular Error & Cosine Similarity ---
        palm_errs = []
        palm_cos = []
        for off in (OFF_LH, OFF_RH):
            rn = _palm_normals(real_xyz, off)
            an = _palm_normals(av_xyz, off)
            ok = (
                both_det[:, off + 0]
                & both_det[:, off + 5]
                & both_det[:, off + 17]
                & np.all(np.isfinite(rn), axis=-1)
                & np.all(np.isfinite(an), axis=-1)
            )
            if np.any(ok):
                c = np.clip(np.sum(rn[ok] * an[ok], axis=-1), -1.0, 1.0)
                palm_cos.append(c)
                palm_errs.append(np.degrees(np.arccos(c)))
        if palm_errs:
            pe_all = np.concatenate(palm_errs)
            pc_all = np.concatenate(palm_cos)
            palm_err_deg = float(np.mean(pe_all))
            palm_cos_sim = float(np.mean(pc_all))
            palm_pct_30 = float(np.mean(pe_all <= 30.0))
            palm_pct_45 = float(np.mean(pe_all <= 45.0))
        else:
            palm_err_deg = palm_cos_sim = palm_pct_30 = palm_pct_45 = float("nan")

        # --- B3: ARKit Blendshapes (51 channels) ---
        Tb = min(real_bs.shape[0], av_bs.shape[0])
        bs_ok = real_bs_det[:Tb] & av_bs_det[:Tb]
        bs_det_rate_av = float(np.mean(av_bs_det[:Tb])) if Tb > 0 else 0.0
        bs_det_rate_real = float(np.mean(real_bs_det[:Tb])) if Tb > 0 else 0.0
        if np.any(bs_ok):
            rb = real_bs[:Tb][bs_ok]
            ab = av_bs[:Tb][bs_ok]
            bs_mae = float(np.mean(np.abs(rb - ab)))
            # Frame-wise spatial Pearson r across the 51 channels
            frame_rs = [_pearson_1d(rb[i], ab[i]) for i in range(rb.shape[0])]
            bs_frame_r = float(np.nanmean(frame_rs)) if any(np.isfinite(frame_rs)) else float("nan")
            # Temporal per-channel Pearson r for active channels (std > 0.02 in real clip)
            active_rs = [
                _pearson_1d(rb[:, j], ab[:, j])
                for j in range(rb.shape[1])
                if np.nanstd(rb[:, j]) > 0.02
            ]
            bs_temporal_r = float(np.nanmean(active_rs)) if any(np.isfinite(active_rs)) else float("nan")
            pooled_real_bs.append(rb.astype(np.float32))
            pooled_av_bs.append(ab.astype(np.float32))
        else:
            bs_mae = bs_frame_r = bs_temporal_r = float("nan")

        # --- B4: Retrieval embeddings ---
        rk, rf = _build_retrieval_embeddings(real_xyz, real_det)
        ak, af = _build_retrieval_embeddings(av_xyz, av_det)
        real_kin_embs.append(rk)
        av_kin_embs.append(ak)
        real_full_embs.append(rf)
        av_full_embs.append(af)

        rows.append(
            {
                "stem": s,
                "frames": int(T),
                "cr_real_overall": float(real_cr[0]),
                "cr_av_overall": float(av_cr[0]),
                "cr_real_lh": float(real_cr[3]),
                "cr_av_lh": float(av_cr[3]),
                "cr_real_rh": float(real_cr[4]),
                "cr_av_rh": float(av_cr[4]),
                "arm_angle_mae_3d_deg": arm_mae_3d,
                "finger_angle_mae_3d_deg": finger_mae_3d,
                "all34_angle_mae_3d_deg": all34_mae_3d,
                "arm_angle_mae_2d_deg": arm_mae_2d,
                "finger_angle_mae_2d_deg": finger_mae_2d,
                "palm_normal_err_deg": palm_err_deg,
                "palm_normal_cos": palm_cos_sim,
                "palm_within_30deg": palm_pct_30,
                "palm_within_45deg": palm_pct_45,
                "arkit_det_real": bs_det_rate_real,
                "arkit_det_av": bs_det_rate_av,
                "arkit_mae": bs_mae,
                "arkit_frame_r": bs_frame_r,
                "arkit_active_temporal_r": bs_temporal_r,
            }
        )

    # Compute Retrieval matrices across all evaluated clips
    rk_mat = np.stack(real_kin_embs, axis=0)
    ak_mat = np.stack(av_kin_embs, axis=0)
    rf_mat = np.stack(real_full_embs, axis=0)
    af_mat = np.stack(av_full_embs, axis=0)

    ret_kin = _retrieval_metrics(ak_mat @ rk_mat.T)
    ret_full = _retrieval_metrics(af_mat @ rf_mat.T)
    for idx, row in enumerate(rows):
        row["retrieval_rank_kin"] = int(ret_kin["ranks"][idx])
        row["retrieval_rank_full"] = int(ret_full["ranks"][idx])

    # Pooled corpus-wide ARKit per-channel Pearson r across all 81k frames
    pooled_ch_r: dict[str, float] = {}
    pooled_ch_mae: dict[str, float] = {}
    if pooled_real_bs:
        R_all = np.concatenate(pooled_real_bs, axis=0)
        A_all = np.concatenate(pooled_av_bs, axis=0)
        pooled_overall_r = _pearson_1d(R_all.reshape(-1), A_all.reshape(-1))
        pooled_overall_mae = float(np.mean(np.abs(R_all - A_all)))
        active_pooled_rs = []
        for j in range(R_all.shape[1]):
            cname = bs_names_ref[j] if j < len(bs_names_ref) else f"ch_{j}"
            r_j = _pearson_1d(R_all[:, j], A_all[:, j])
            m_j = float(np.mean(np.abs(R_all[:, j] - A_all[:, j])))
            pooled_ch_r[cname] = r_j
            pooled_ch_mae[cname] = m_j
            if np.nanstd(R_all[:, j]) > 0.02 and np.isfinite(r_j):
                active_pooled_rs.append(r_j)
        pooled_active_ch_mean_r = float(np.mean(active_pooled_rs)) if active_pooled_rs else float("nan")
        pooled_active_ch_count = len(active_pooled_rs)
    else:
        pooled_overall_r = pooled_overall_mae = pooled_active_ch_mean_r = float("nan")
        pooled_active_ch_count = 0

    def _agg(key: str) -> dict[str, float]:
        vals = np.array([r[key] for r in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return {"mean": float("nan"), "std": float("nan"), "median": float("nan"), "p90": float("nan"), "n": 0}
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
            "p90": float(np.percentile(vals, 90)),
            "n": int(len(vals)),
        }

    # Sort worst outliers by composite error (all34 angle MAE + palm normal error)
    scored_outliers = sorted(
        rows,
        key=lambda r: (
            (r["all34_angle_mae_3d_deg"] if np.isfinite(r["all34_angle_mae_3d_deg"]) else 999.0)
            + (r["palm_normal_err_deg"] if np.isfinite(r["palm_normal_err_deg"]) else 999.0)
        ),
        reverse=True,
    )

    summary = {
        "clips_evaluated": len(rows),
        "clips_failed": len(failed),
        "total_frames": int(sum(r["frames"] for r in rows)),
        "parseability_cr": {
            "real_overall": _agg("cr_real_overall"),
            "avatar_overall": _agg("cr_av_overall"),
            "real_lh": _agg("cr_real_lh"),
            "avatar_lh": _agg("cr_av_lh"),
            "real_rh": _agg("cr_real_rh"),
            "avatar_rh": _agg("cr_av_rh"),
        },
        "joint_angle_mae_deg": {
            "arm_4joints_3d": _agg("arm_angle_mae_3d_deg"),
            "finger_30joints_3d": _agg("finger_angle_mae_3d_deg"),
            "combined_34joints_3d": _agg("all34_angle_mae_3d_deg"),
            "arm_4joints_2d": _agg("arm_angle_mae_2d_deg"),
            "finger_30joints_2d": _agg("finger_angle_mae_2d_deg"),
        },
        "palm_normal": {
            "angular_error_deg": _agg("palm_normal_err_deg"),
            "cosine_similarity": _agg("palm_normal_cos"),
            "within_30deg": _agg("palm_within_30deg"),
            "within_45deg": _agg("palm_within_45deg"),
        },
        "arkit_blendshapes_51": {
            "det_rate_real": _agg("arkit_det_real"),
            "det_rate_avatar": _agg("arkit_det_av"),
            "per_clip_mae": _agg("arkit_mae"),
            "per_clip_frame_pearson_r": _agg("arkit_frame_r"),
            "per_clip_active_temporal_r": _agg("arkit_active_temporal_r"),
            "pooled_overall_pearson_r": pooled_overall_r,
            "pooled_overall_mae": pooled_overall_mae,
            "pooled_active_channels_count": pooled_active_ch_count,
            "pooled_active_channels_mean_r": pooled_active_ch_mean_r,
            "top_channels_by_r": sorted(
                [(k, v) for k, v in pooled_ch_r.items() if np.isfinite(v)],
                key=lambda kv: kv[1],
                reverse=True,
            )[:12],
        },
        "gloss_retrieval_fixed_L64": {
            "kinematics_only": {k: v for k, v in ret_kin.items() if k != "ranks"},
            "full_phonology": {k: v for k, v in ret_full.items() if k != "ranks"},
        },
        "worst_20_outliers": [
            {
                "stem": r["stem"],
                "all34_mae_deg": round(r["all34_angle_mae_3d_deg"], 2) if np.isfinite(r["all34_angle_mae_3d_deg"]) else None,
                "palm_err_deg": round(r["palm_normal_err_deg"], 2) if np.isfinite(r["palm_normal_err_deg"]) else None,
                "arkit_frame_r": round(r["arkit_frame_r"], 3) if np.isfinite(r["arkit_frame_r"]) else None,
                "retrieval_rank_full": r["retrieval_rank_full"],
            }
            for r in scored_outliers[:20]
        ],
    }

    if not args.stems and args.limit == 0:
        args.out_summary.parent.mkdir(parents=True, exist_ok=True)
        args.out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if rows:
            with args.out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        print(f"Saved summary -> {args.out_summary}")
        print(f"Saved per-clip CSV -> {args.out_csv}")

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
