#!/usr/bin/env bash
# Phase 3 sweep, in the priority order the project owner set on 2026-08-21.
#
# WHY A DRIVER AND NOT ONE INVOCATION
#
# run_experiment_matrix.py knows the shape of each stage; it does not know which
# stage matters most when the GPU budget runs out before the matrix does. That
# ordering is a project decision, so it lives here, in one place, readable
# without reading Python. Each line below is one already-tested invocation.
#
# THE ORDER, AND THE REASON FOR IT
#
#   1. DKT + AKT main matrix   -- the headline comparison of Chapter 4. Cheap
#                                 and nearly finished; nothing else is worth
#                                 GPU while a cell of this is missing.
#   2. RQ1 (window sweep)      -- 3.4h for the whole question. The other half of
#                                 RQ1 needs no GPU at all (analyse_rq1.py reads
#                                 the checkpoints), so this is all RQ1 costs.
#   3. RQ3 (AKT ablations)     -- 14.5h. The project's own contribution beyond
#                                 replication, and it uses only the cheap model.
#   4. GKT main matrix         -- 1 seed x 3 folds. Junyi excluded here; see the
#                                 note at stage 6.
#   5. RQ2 dense contrast      -- assist2009 + statics2011 only.
# GKT on Junyi is not a stage. It was dropped on 2026-08-21: ~15.6h per fold
# (27.5 min/epoch x ~34 epochs to early stopping) puts the main-matrix and RQ2
# cells together at ~78h, against ~36h for everything else in Phase 3. The
# switch is RUN_GKT_JUNYI in run_experiment_matrix.py, which carries the full
# reasoning; there is deliberately no command here that starts it, because the
# only way to spend 78h by accident is to leave one lying around.
#
# Every stage resumes: a run with metrics.json is skipped, so re-running this
# script after an interruption costs nothing but the run that was in flight.
#
# Usage:
#   bash scripts/run_phase3.sh              # run every stage in order
#   bash scripts/run_phase3.sh --dry-run    # price the plan, run nothing
set -uo pipefail

# Run from an immutable snapshot of this file.
#
# bash reads a script lazily, remembering a byte offset between top-level
# commands. Editing this file while a multi-day sweep is running therefore
# shifts the offset under the running shell, which resumes mid-token and
# executes garbage. That is a silent, expensive failure -- so the first thing
# the script does is copy itself somewhere nothing edits and hand over.
#
# The project root travels in PHASE3_ROOT rather than being re-derived from
# $0. The snapshot lives in experiments/logs/, so `dirname $0`/.. would resolve
# to experiments/ on the second pass and every stage would die with 127.
if [[ "${PHASE3_PINNED:-}" != "1" ]]; then
  cd "$(dirname "$0")/.."
  PHASE3_ROOT="$PWD"
  mkdir -p experiments/logs
  PINNED="$PHASE3_ROOT/experiments/logs/phase3_driver.pinned.sh"
  cp "$0" "$PINNED"
  echo "[driver] root=$PHASE3_ROOT snapshot=$PINNED (edits to scripts/run_phase3.sh are now safe)"
  PHASE3_PINNED=1 PHASE3_ROOT="$PHASE3_ROOT" exec bash "$PINNED" "$@"
fi
cd "$PHASE3_ROOT"

EXTRA=("$@")
RUN=(.venv/bin/python scripts/run_experiment_matrix.py)
LOG=experiments/logs/phase3_driver.log
mkdir -p experiments/logs

stage() {
  local label=$1; shift
  echo "" | tee -a "$LOG"
  echo "=== [$(date -Is)] stage: ${label} ===" | tee -a "$LOG"
  # No `set -e`: a stage that fails must not stop the stages after it. A GKT
  # OOM is expected on this hardware and says nothing about whether RQ3 can run.
  "${RUN[@]}" "$@" "${EXTRA[@]}" 2>&1 | tee -a "$LOG"
  echo "--- [$(date -Is)] stage ${label} exit=${PIPESTATUS[0]} ---" | tee -a "$LOG"
}

stage "1/5 DKT+AKT main matrix"   --filter 'model=dkt,akt'
stage "2/5 RQ1 window sweep"      --variants rq1
stage "3/5 RQ3 AKT ablations"     --variants rq3
stage "4/5 GKT main matrix"       --filter 'model=gkt'
stage "5/5 RQ2 dense contrast"    --variants rq2

echo "" | tee -a "$LOG"
echo "=== [$(date -Is)] driver finished. GKT-Junyi was not part of the plan. ===" | tee -a "$LOG"
.venv/bin/python scripts/aggregate_results.py --coverage 2>&1 | tee -a "$LOG"
