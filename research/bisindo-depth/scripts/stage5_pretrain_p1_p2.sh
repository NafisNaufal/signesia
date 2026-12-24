#!/usr/bin/env bash
# Stage 5 (server): masked-pose pretraining on the BISINDO dictionary (P1) and the size-matched
# ASL Citizen subset (P2), each in 2D (xy) and with hand-local depth (xyz, D8 inputs), equal
# step budgets; then fine-tune arms {scratch, P1, P2} x inputs {D0, D8} x k {0, 1, 2, 5}.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
ROOT=../../../data/external/asl_citizen/ASL_Citizen
POSE=../../../data/external/asl_citizen_pose
STEPS=${STEPS:-20000}
mkdir -p runs/ckpt runs/logs
M=runs/cache/asl_matched_body_hands-raw-zhandlocal.npz
[ -f "$M" ] || uv run --frozen python -m bisindo_depth.cache asl_citizen "$POSE" "$M" \
  --asl-root "$ROOT" --clips runs/asl/matched.clips.json --depth handlocal --workers 6

P="uv run --frozen python -m bisindo_depth.train pretrain --steps $STEPS --seed 0"
pre() {  # name cache channels
  [ -f "runs/ckpt/$1.pt" ] || $P --cache "$2" --channels "$3" --out "runs/ckpt/$1.pt" > "runs/logs/pretrain_$1.out" 2>&1
}
( export CUDA_VISIBLE_DEVICES=0
  pre p1_xy runs/cache/dictionary_body_hands-raw.npz xy
  pre p2_xy runs/cache/asl_matched_body_hands-raw.npz xy ) &
( export CUDA_VISIBLE_DEVICES=1
  pre p1_xyz runs/cache/dictionary_body_hands-raw-zhandlocal.npz xyz
  pre p2_xyz "$M" xyz ) &
wait

W=runs/cache/wl_bisindo_body_hands
G="uv run --frozen python -m bisindo_depth.grid --out runs/finetune --k 0 --k 1 --k 2 --k 5"
ARMS=(--arm scratch --arm P1xy=runs/ckpt/p1_xy.pt --arm P2xy=runs/ckpt/p2_xy.pt
      --arm P1xyz=runs/ckpt/p1_xyz.pt --arm P2xyz=runs/ckpt/p2_xyz.pt)
VARS=(--variant "D0=$W-raw.npz" --variant "D8=$W-raw-zhandlocal.npz,channels=xyz")
for shard in 0 1; do
  CUDA_VISIBLE_DEVICES=$shard $G "${VARS[@]}" "${ARMS[@]}" --shard "$shard/2" \
    > "runs/logs/stage5_shard$shard.out" 2>&1 < /dev/null &
done
wait
uv run --frozen python -m bisindo_depth.summarize runs/finetune --reference D0/scratch \
  --out runs/finetune/summary_stage5.json > runs/logs/stage5_summary.txt
