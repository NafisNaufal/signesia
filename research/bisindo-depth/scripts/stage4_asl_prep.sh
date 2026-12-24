#!/usr/bin/env bash
# Stage 4 (server): ASL Citizen pose data with the same MediaPipe 0.10.21 extractor.
# Size-matched subset first (fast), then the full official train split (long, CPU-bound).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
ROOT=../../../data/external/asl_citizen/ASL_Citizen
POSE=../../../data/external/asl_citizen_pose
mkdir -p runs/asl runs/logs runs/cache
while pgrep -x unzip >/dev/null; do sleep 60; done  # wait for the archive to finish unpacking
# NOTE: the 250 GB user quota is tight; the ASL zip was deleted after unpacking (2026-10-04).

uv run --frozen python -m bisindo_depth.select_asl "$ROOT" matched runs/asl/matched --n-glosses 1033 --seed 0
uv run --frozen python -m bisindo_depth.select_asl "$ROOT" full runs/asl/full

uv run --frozen bisindo-extract "$ROOT" "$POSE" --list runs/asl/matched.videos.txt --workers 10 \
  --log runs/logs/asl_matched_extract.jsonl --summary runs/logs/asl_matched_extract_summary.json
for depth in none anchored; do
  tag=$([ "$depth" = none ] && echo raw || echo raw-zanchored)
  out="runs/cache/asl_matched_body_hands-$tag.npz"
  [ -f "$out" ] || uv run --frozen python -m bisindo_depth.cache asl_citizen "$POSE" "$out" \
    --asl-root "$ROOT" --clips runs/asl/matched.clips.json --depth "$depth" --workers 10
done

uv run --frozen bisindo-extract "$ROOT" "$POSE" --list runs/asl/full.videos.txt --workers 10 \
  --log runs/logs/asl_full_extract.jsonl --summary runs/logs/asl_full_extract_summary.json
for depth in none handlocal; do
  tag=$([ "$depth" = none ] && echo raw || echo raw-zhandlocal)
  out="runs/cache/asl_full_body_hands-$tag.npz"
  [ -f "$out" ] || uv run --frozen python -m bisindo_depth.cache asl_citizen "$POSE" "$out" \
    --asl-root "$ROOT" --clips runs/asl/full.clips.json --depth "$depth" --workers 10
done
