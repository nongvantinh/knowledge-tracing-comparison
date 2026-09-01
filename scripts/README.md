# Scripts

Command-line entry points. All of them are run through `uv`:

```bash
uv run python scripts/<name>.py --help
```

| Script | Purpose | Implemented in |
|--------|---------|----------------|
| `download_data.py` | Fetch raw benchmark archives into `data/raw/` | Phase 1 (Week 2) |
| `preprocess.py` | Raw logs → padded learner sequences in `data/processed/` | Phase 1 (Week 3) |
| `build_graph.py` | Knowledge-concept graphs for GKT | Phase 1 (Week 3) |
| `make_dataset_table.py` | `data/processed/` → `reports/latex/tables/dataset_stats.tex` (Table 3.1) | Phase 1 (Week 2) |
| `train.py` | Train one model on one fold from a YAML config | Phase 2 (Week 4) |
| `run_experiment_matrix.py` | The Phase 3 matrix and the RQ variants, resumable | Phase 3 (Week 9) |
| `aggregate_results.py` | `experiments/results/` → Chapter 4's tables + `all_runs.csv` | Phase 3 (Week 11) |
| `analyse_rq1.py` | Re-score saved checkpoints, AUC by position within the sequence | Phase 3 (Week 10) |
| `make_figures.py` | `experiments/results/` → Chapter 4's figures in `reports/figures/` | Phase 3 (Week 11) |
| `make_slide_numbers.py` | `all_runs.csv` → `reports/slides/numbers.tex` (the deck's headline numbers as LaTeX macros) | Phase 4 (Week 14) |
| `make_report.py` | Run every generator above in one command | Phase 3 (Week 11) |
| `evaluate.py` | Evaluate a checkpoint on the test split | Phase 2 (Week 8) |
| `run_phase3.sh` | Drives the whole Phase 3 sweep in priority order, unattended | Phase 3 (Week 9) |
| `run_all_experiments.sh` | Superseded by `run_experiment_matrix.py` | — |

Everything is implemented except `evaluate.py`; see `docs/PLAN.md`. `train.py`
trains all three models (`dkt`, `gkt`, `akt`).

## Running the experiment matrix

To run all of Phase 3, use the driver rather than the individual invocations:

```bash
bash scripts/run_phase3.sh --dry-run    # price every stage, run nothing
bash scripts/run_phase3.sh              # run all five stages in priority order
```

The driver exists for the ordering, not for the shape of the matrix: it encodes
which stage matters most when the GPU budget runs out before the matrix does,
which is a project decision rather than a property of the matrix. It also copies
itself to `experiments/logs/phase3_driver.pinned.sh` and runs from that copy,
because bash reads a script lazily by byte offset -- editing this file during a
multi-day sweep would otherwise make the running shell resume mid-token.

For one stage or one cell, call the runner directly:

```bash
uv run python scripts/run_experiment_matrix.py --dry-run            # plan + time estimate
uv run python scripts/run_experiment_matrix.py                      # main matrix
uv run python scripts/run_experiment_matrix.py --variants rq2       # RQ variants
uv run python scripts/run_experiment_matrix.py --filter model=akt --max-hours 4
```

## RQ1 by position

`analyse_rq1.py` re-scores every saved checkpoint and slices the metrics by
position within the learner's history. That costs hours of GPU, so a change to
the *table* rather than the *scores* should not pay for it:

```bash
uv run python scripts/analyse_rq1.py              # re-score, then build the table
uv run python scripts/analyse_rq1.py --from-csv   # rebuild the table only
```

Two cautions the table itself repeats. The position bands do not hold the same
learners -- only those whose history reached 100 steps appear in the last one --
so a drop can be memory decay or it can be sample selection, and only a
benchmark with long typical sequences (Statics2011, median 634) separates them.
And the table reports main-matrix runs only: the window-sweep variants trained at
`max_seq_len` 50 and 100 have no 101--200 band at all.

**The matrix is not symmetric, by decision.** DKT and AKT run 3 seeds x 5 folds
on all four datasets; GKT runs 1 seed x 3 folds; GKT on Junyi does not run at
all (`RUN_GKT_JUNYI`, ~15.6 h per fold). `docs/PLAN.md` section 3.4 has the
measurements and the reasoning. Undersized cells are marked `*` in the generated
tables automatically, from the run count on disk -- so a reduced cell cannot be
printed as a full one even if the person writing the report forgets.

It resumes: any run that already has `metrics.json` is skipped, so an
interrupted sweep continues rather than repeating a day of GPU. Each run is a
subprocess, so one out-of-memory failure neither kills the queue nor leaks
allocator state into the next run, and the bundled cuDNN is put on
`LD_LIBRARY_PATH` for the children automatically.

Result directories are named `<model>_<dataset>[_<tag>]_seed<seed>_fold<fold>`.
The seed is part of the name because without it a second seed would silently
overwrite the first, and the mean-and-standard-deviation table would be computed
from one number repeated three times.

Any config key can be overridden without a new file:

```bash
uv run python scripts/train.py --model gkt --dataset junyi --set model.graph.type=prerequisite
uv run python scripts/train.py --model akt --dataset assist2009 --set model.use_rasch=false
```

Values are parsed as YAML, so `false` arrives as a boolean rather than as the
truthy string `"false"` — which would run the opposite of the requested
ablation.

```bash
uv run python scripts/train.py --model dkt --dataset assist2009 --fold 0
uv run python scripts/train.py --model gkt --dataset statics2011 --fold 0
uv run python scripts/train.py --model akt --dataset assist2009 --dry-run
uv run python scripts/train.py --model dkt --dataset junyi --fold 0 --smoke
```

`--smoke` writes to `<run>_smoke/` so a wiring check never overwrites a
converged run's numbers. Exit codes: `2` config error, `1` missing data, `3`
unregistered model, `4` unusable CUDA runtime.

Order to rebuild everything from raw files:

```bash
uv run python scripts/download_data.py    --check
uv run python scripts/preprocess.py       --dataset all
uv run python scripts/build_graph.py      --dataset all
uv run python scripts/make_dataset_table.py
```

Order to rebuild every number in the report from finished runs:

```bash
uv run python scripts/make_report.py        # or --skip-rq1 with no GPU
(cd reports/latex  && make)                 # -> main.pdf
(cd reports/slides && make)                 # -> slides.pdf
```

`make_report.py` also refreshes `reports/slides/numbers.tex`, so the defence deck
cannot drift from Chapter 4: both read the same run files, and neither has a
number typed into it by hand.

Junyi is the expensive one: ~5 minutes and ~4.7 GB RAM for the full 25.9M-row log.
Pass `--max-learners N` to `preprocess.py` for a learner-level subsample.
