#!/usr/bin/env bash
# Stage 1 (server): feature caches for WL-BISINDO and the BISINDO dictionary (2D and the RQ4
# depth modes), the depth audit on WL-BISINDO, then a scratch baseline on one held-out signer
# as a sanity check against the published signer-independent numbers.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
DATA=../../../data
mkdir -p runs/cache runs/logs runs/audit runs/sanity

build() {  # source pose_dir tag extra-args...
  local src=$1 dir=$2 tag=$3; shift 3
  local out="runs/cache/${src}_${tag}.npz"
  [ -f "$out" ] || uv run --frozen python -m bisindo_depth.cache "$src" "$dir" "$out" --workers 10 "$@"
}
for src_dir in "wl_bisindo $DATA/external/wl_bisindo_pose" "dictionary $DATA/pose_original"; do
  set -- $src_dir
  build $1 $2 body_hands-raw
  build $1 $2 body_hands-spline --interpolate
  build $1 $2 body_hands-raw-zthesis --depth thesis
  build $1 $2 body_hands-raw-zscaled --depth scaled
  build $1 $2 body_hands-raw-zanchored --depth anchored
  build $1 $2 body_hands-raw-zanchored-normxy --depth anchored --norm-scale xy
done

# Depth audit on WL-BISINDO (dictionary audit is run locally / here too for one table).
uv run --frozen python -m bisindo_depth.z_audit "$DATA/external/wl_bisindo_pose" \
  --out runs/audit/z_audit_wl_bisindo.json --clips runs/audit/z_clips_wl_bisindo.csv
uv run --frozen python -m bisindo_depth.z_audit "$DATA/pose_original" \
  --out runs/audit/z_audit_dictionary.json --clips runs/audit/z_clips_dictionary.csv

# Sanity baseline: scratch model, 2D, held-out signer 4, seed 0.
CUDA_VISIBLE_DEVICES=0 uv run --frozen python -m bisindo_depth.train finetune \
  --cache runs/cache/wl_bisindo_body_hands-raw.npz --test-signer banten4 --seed 0 \
  --out runs/sanity/scratch_banten4_seed0.json
