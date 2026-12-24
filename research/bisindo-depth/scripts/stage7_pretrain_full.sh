#!/usr/bin/env bash
# Stage 7 (server): RQ1 remaining arms, equal 20k-step masked-pose budget unless noted.
#   P3  full ASL Citizen train split (40,154 clips)
#   P4  dictionary + full ASL, sources sampled uniformly (mixed)
#   P5  two-stage (proposed): P3 checkpoint + 5k continued steps on the BISINDO dictionary
#   P3c P3 + 5k more ASL steps (compute control for P5: same total steps, no dictionary)
# each in 2D (xy, D0 inputs) and hand-local depth (xyz, D8 inputs); then the fine-tuning grid.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
mkdir -p runs/ckpt runs/logs
P="uv run --frozen python -m bisindo_depth.train pretrain --seed 0"
pre() {  # name channels steps [extra args...]
  local name=$1 ch=$2 steps=$3; shift 3
  [ -f "runs/ckpt/$name.pt" ] || $P --channels "$ch" --steps "$steps" --out "runs/ckpt/$name.pt" "$@" \
    > "runs/logs/pretrain_$name.out" 2>&1
}
DICT_XY=runs/cache/dictionary_body_hands-raw.npz;  ASL_XY=runs/cache/asl_full_body_hands-raw.npz
DICT_Z=runs/cache/dictionary_body_hands-raw-zhandlocal.npz;  ASL_Z=runs/cache/asl_full_body_hands-raw-zhandlocal.npz
( export CUDA_VISIBLE_DEVICES=0
  pre p3_xy xy 20000 --cache "$ASL_XY"
  pre p4_xy xy 20000 --cache "$DICT_XY" --cache "$ASL_XY"
  pre p5_xy xy 5000 --cache "$DICT_XY" --init runs/ckpt/p3_xy.pt --warmup 250 --lr 2e-4
  pre p3c_xy xy 5000 --cache "$ASL_XY" --init runs/ckpt/p3_xy.pt --warmup 250 --lr 2e-4 ) &
( export CUDA_VISIBLE_DEVICES=1
  pre p3_xyz xyz 20000 --cache "$ASL_Z"
  pre p4_xyz xyz 20000 --cache "$DICT_Z" --cache "$ASL_Z"
  pre p5_xyz xyz 5000 --cache "$DICT_Z" --init runs/ckpt/p3_xyz.pt --warmup 250 --lr 2e-4
  pre p3c_xyz xyz 5000 --cache "$ASL_Z" --init runs/ckpt/p3_xyz.pt --warmup 250 --lr 2e-4 ) &
wait

W=runs/cache/wl_bisindo_body_hands
ARMS=(--arm scratch
      --arm P3xy=runs/ckpt/p3_xy.pt --arm P4xy=runs/ckpt/p4_xy.pt --arm P5xy=runs/ckpt/p5_xy.pt --arm P3cxy=runs/ckpt/p3c_xy.pt
      --arm P3xyz=runs/ckpt/p3_xyz.pt --arm P4xyz=runs/ckpt/p4_xyz.pt --arm P5xyz=runs/ckpt/p5_xyz.pt --arm P3cxyz=runs/ckpt/p3c_xyz.pt)
VARS=(--variant "D0=$W-raw.npz" --variant "D8=$W-raw-zhandlocal.npz,channels=xyz")
for shard in 0 1; do
  CUDA_VISIBLE_DEVICES=$shard uv run --frozen python -m bisindo_depth.grid "${VARS[@]}" "${ARMS[@]}" \
    --out runs/finetune --k 0 --k 1 --k 2 --k 5 --shard "$shard/2" \
    > "runs/logs/stage7_shard$shard.out" 2>&1 < /dev/null &
done
wait
for ref in D0/scratch D8/scratch; do
  uv run --frozen python -m bisindo_depth.summarize runs/finetune --reference "$ref" \
    --out "runs/finetune/summary_stage7_${ref%%/*}.json" > "runs/logs/stage7_summary_${ref%%/*}.txt"
done
