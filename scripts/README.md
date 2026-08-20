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
| `evaluate.py` | Evaluate a checkpoint on the test split | Phase 2 (Week 8) |
| `run_all_experiments.sh` | Full 3 × 4 × 3 experiment matrix | Phase 3 (Week 9) |
| `make_report.py` | Aggregate results → LaTeX tables + figures | Phase 3 (Week 11) |

`download_data.py`, `preprocess.py`, `build_graph.py`, `make_dataset_table.py` and
`train.py` are implemented. `evaluate.py`, `make_report.py` and
`run_all_experiments.sh` still raise `NotImplementedError`; see `docs/PLAN.md`.

`train.py` trains `dkt` and `gkt` today; `akt` arrives in Phase 2 week 7. For a
model that does not exist yet, `--dry-run` still verifies config, data and split
integrity.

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

Junyi is the expensive one: ~5 minutes and ~4.7 GB RAM for the full 25.9M-row log.
Pass `--max-learners N` to `preprocess.py` for a learner-level subsample.
