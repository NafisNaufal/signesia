#!/usr/bin/env bash
# Stage 3 (server): depth follow-ups after stage 2 showed every z variant hurts.
#  (a) new variants: per-clip z standardisation (D7) and hand-local depth only (D8), 5 seeds
#  (b) seeds 3-4 for the key stage-2 variants (-> 5 seeds each)
#  (c) learning curves k = 1, 2, 5 for 2D, raw z, hand-local z and thesis spline
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
DATA=../../../data
C=runs/cache/wl_bisindo_body_hands
for src_dir in "wl_bisindo $DATA/external/wl_bisindo_pose" "dictionary $DATA/pose_original"; do
  set -- $src_dir
  out="runs/cache/${1}_body_hands-raw-zhandlocal.npz"
  [ -f "$out" ] || uv run --frozen python -m bisindo_depth.cache "$1" "$2" "$out" --depth handlocal --workers 10
done
A="$C-raw-zanchored.npz"; H="$C-raw-zhandlocal.npz"
NEW=(--variant "D7a=$A,channels=xyz,zstd=1" --variant "D7s=$C-raw-zscaled.npz,channels=xyz,zstd=1"
     --variant "D8=$H,channels=xyz" --variant "D8s2=$H,channels=xyz,sz=2")
KEY=(--variant "D0=$C-raw.npz" --variant "D1=$C-raw-zthesis.npz,channels=xyz"
     --variant "D2=$C-raw-zscaled.npz,channels=xyz" --variant "D3=$A,channels=xyz"
     --variant "S1=$C-spline.npz" --variant "D6z=$A,channels=z")
CURVE=(--variant "D0=$C-raw.npz" --variant "D2=$C-raw-zscaled.npz,channels=xyz"
       --variant "D8=$H,channels=xyz" --variant "S1=$C-spline.npz")
G="uv run --frozen python -m bisindo_depth.grid --arm scratch --out runs/finetune"
for shard in 0 1; do
  (
    export CUDA_VISIBLE_DEVICES=$shard
    $G "${NEW[@]}" --seed 0 --seed 1 --seed 2 --seed 3 --seed 4 --shard "$shard/2"
    $G "${KEY[@]}" --seed 3 --seed 4 --shard "$shard/2"
    $G "${CURVE[@]}" --k 1 --k 2 --k 5 --shard "$shard/2"
  ) > "runs/logs/stage3_shard$shard.out" 2>&1 < /dev/null &
done
wait
uv run --frozen python -m bisindo_depth.summarize runs/finetune --reference D0/scratch \
  --out runs/finetune/summary_stage3.json > runs/logs/stage3_summary.txt
