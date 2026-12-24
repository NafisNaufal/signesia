#!/usr/bin/env bash
# Run stage 6 (depth repair on recognition) then stage 7 (RQ1 full-ASL / mixed / two-stage arms).
set -uo pipefail
cd "$(dirname "$0")/.."
bash scripts/stage6_depth_repair.sh > runs/logs/stage6.out 2>&1 || echo "stage6 failed" >> runs/logs/stage6.out
bash scripts/stage7_pretrain_full.sh > runs/logs/stage7.out 2>&1 || echo "stage7 failed" >> runs/logs/stage7.out
echo done > runs/logs/stage6_7.done
