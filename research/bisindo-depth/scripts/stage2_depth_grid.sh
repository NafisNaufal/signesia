#!/usr/bin/env bash
# Stage 2 (server): RQ4 depth variants + the 2D spline variant (RQ2), scratch initialisation,
# 4 held-out signers x 3 seeds, sharded over both GPUs. Resumable (existing results skipped).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
C=runs/cache/wl_bisindo_body_hands
A="$C-raw-zanchored.npz"
VARIANTS=(
  --variant "D0=$C-raw.npz"                                   # 2D baseline
  --variant "S1=$C-spline.npz"                                # 2D + thesis cubic spline (RQ2)
  --variant "D1=$C-raw-zthesis.npz,channels=xyz"              # 3D as the thesis stores it (z ~ 0)
  --variant "D2=$C-raw-zscaled.npz,channels=xyz"              # z rescaled to x units
  --variant "D3=$A,channels=xyz"                              # + depth anchoring of the hands
  --variant "D3n=$C-raw-zanchored-normxy.npz,channels=xyz"    # D3 with 2D-distance normalisation
  --variant "D4s1=$A,channels=xyz,sz=1"                       # D3 + smooth z only
  --variant "D4s2=$A,channels=xyz,sz=2"
  --variant "D4s4=$A,channels=xyz,sz=4"
  --variant "D5=$A,channels=xyz,sz=2,sxy=2"                   # D3 + smooth all axes (control)
  --variant "D5xy=$C-raw.npz,sxy=2"                           # 2D + smooth x, y (control)
  --variant "D6x=$A,channels=x"                               # single-axis information
  --variant "D6y=$A,channels=y"
  --variant "D6z=$A,channels=z"
)
mkdir -p runs/logs
for shard in 0 1; do
  CUDA_VISIBLE_DEVICES=$shard nohup uv run --frozen python -m bisindo_depth.grid "${VARIANTS[@]}" \
    --arm scratch --out runs/finetune --shard "$shard/2" \
    > "runs/logs/stage2_shard$shard.out" 2>&1 < /dev/null &
done
wait
uv run --frozen python -m bisindo_depth.summarize runs/finetune --reference D0/scratch \
  --out runs/finetune/summary_stage2.json > runs/logs/stage2_summary.txt
