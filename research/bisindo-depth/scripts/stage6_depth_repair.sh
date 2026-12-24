#!/usr/bin/env bash
# Stage 6 (server): repaired depth (calibrated / world, alphas fitted on the 1,033-clip dictionary)
# tested on WL-BISINDO recognition, plus label-free depth checks on WL-BISINDO (do the
# dictionary-fitted alphas transfer to a different camera?).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
DATA=../../../data
mkdir -p runs/audit runs/logs
for depth in calibrated world; do
  out="runs/cache/wl_bisindo_body_hands-raw-z$depth.npz"
  [ -f "$out" ] || uv run --frozen python -m bisindo_depth.cache wl_bisindo "$DATA/external/wl_bisindo_pose" "$out" \
    --depth "$depth" --workers 6
done
uv run --frozen python -m bisindo_depth.bone_consistency "$DATA/external/wl_bisindo_pose" \
  --out runs/audit/bone_consistency_wl_bisindo.json > runs/logs/stage6_bone.txt 2>&1 &
uv run --frozen python -m bisindo_depth.depth_eval "$DATA/external/wl_bisindo_pose" \
  --out runs/audit/depth_eval_wl_bisindo.json > runs/logs/stage6_depth_eval.txt 2>&1 &

C=runs/cache/wl_bisindo_body_hands
VARS=(--variant "D9=$C-raw-zcalibrated.npz,channels=xyz" --variant "D9s2=$C-raw-zcalibrated.npz,channels=xyz,sz=2"
      --variant "D10=$C-raw-zworld.npz,channels=xyz" --variant "D10s2=$C-raw-zworld.npz,channels=xyz,sz=2")
for shard in 0 1; do
  CUDA_VISIBLE_DEVICES=$shard uv run --frozen python -m bisindo_depth.grid "${VARS[@]}" --arm scratch \
    --out runs/finetune --seed 0 --seed 1 --seed 2 --seed 3 --seed 4 --k 0 --k 1 --k 2 --k 5 --shard "$shard/2" \
    > "runs/logs/stage6_shard$shard.out" 2>&1 < /dev/null &
done
wait
uv run --frozen python -m bisindo_depth.summarize runs/finetune --reference D0/scratch \
  --out runs/finetune/summary_stage6.json > runs/logs/stage6_summary.txt
