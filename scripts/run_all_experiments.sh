#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Run the full experiment matrix: 3 models x 4 datasets x 3 seeds.
# Implemented in Phase 3 (docs/PLAN.md, task 3.1.2).
# ---------------------------------------------------------------------------
set -euo pipefail

MODELS=(dkt gkt akt)
DATASETS=(assist2009 assist2017 statics2011 junyi)
SEEDS=(42 1337 2024)

echo "TODO: implement in Phase 3 — see docs/PLAN.md"
echo "Planned runs: $(( ${#MODELS[@]} * ${#DATASETS[@]} * ${#SEEDS[@]} ))"

# for model in "${MODELS[@]}"; do
#   for dataset in "${DATASETS[@]}"; do
#     for seed in "${SEEDS[@]}"; do
#       uv run python scripts/train.py \
#         --config "experiments/configs/${model}_${dataset}.yaml" \
#         --seed "${seed}"
#     done
#   done
# done
exit 1
