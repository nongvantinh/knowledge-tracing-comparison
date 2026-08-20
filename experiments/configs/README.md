# Experiment configurations

Configs are **layered**, so every fact is stated exactly once:

```
_base.yaml            defaults shared by every run
  └─ datasets/<dataset>.yaml   everything true of a benchmark, whatever the model
       └─ <model>_<dataset>.yaml   the run itself
```

A file names its parents with `_base_` (a path, or a list, relative to that
file). Parents merge left to right and the child wins. Mappings merge key by
key; lists are replaced whole, because a half-overridden list is never what
anyone means.

Naming convention: `<model>_<dataset>.yaml`, e.g. `akt_assist2017.yaml`.

```bash
uv run python scripts/train.py --model dkt --dataset assist2009 --fold 0
uv run python scripts/train.py --config experiments/configs/dkt_junyi.yaml --dry-run
```

## Status

|       | assist2009 | assist2017 | statics2011 | junyi |
|-------|:----------:|:----------:|:-----------:|:-----:|
| dkt   | ✅ | ✅ | ✅ | ✅ |
| gkt   | ✅ | ⬜ | ⬜ | ⬜ |
| akt   | ✅ | ⬜ | ⬜ | ⬜ |

The remaining six land with their models in Phase 2 weeks 6–7 (docs/PLAN.md,
task 2.5.5). Ablation variants for RQ1–RQ3 are generated programmatically by
`scripts/run_all_experiments.sh` rather than stored as separate files.

## What the loader refuses

`src/utils/config.py` validates before any data is touched, because the
alternative is a crash — or a silently wrong run — minutes into training:

| Rejected | Why |
|---|---|
| an unknown top-level section (`trian:`) | it would merge in silently while the real `train` block kept its defaults |
| `data.split.strategy: by_interaction` | a learner would straddle train and test, inflating AUC (PLAN task 1.3.3) |
| `train.early_stopping.mode: min` on an AUC monitor | it would keep the *worst* epoch |
| non-positive `epochs` / `batch_size` / `learning_rate` | fails immediately instead of after data loading |

## Junyi trains on a subsample

`datasets/junyi.yaml` sets `subsample_learners: 20000` and
`processed_name: junyi_sub20000`. The full 191,874-learner build stays in
`data/processed/junyi/` for Table 3.1; the subsample lives beside it, and
`scripts/train.py` refuses to start if the two disagree. Build it with:

```bash
uv run python scripts/preprocess.py  --dataset junyi --max-learners 20000
uv run python scripts/build_graph.py --dataset junyi --processed-name junyi_sub20000
```
