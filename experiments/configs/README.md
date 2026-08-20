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
| gkt   | ✅ | ✅ | ✅ | ⚠️ |
| akt   | ✅ | ✅ | ✅ | ✅ |

⚠️ `gkt_junyi` runs at a deliberately narrowed `hidden_size: 32`, which is the
only one of the four GKT configs not at full width. At the width used elsewhere
a fold measured ~26 hours on the project's 4 GB GPU; narrowed it is ~27.5
min/epoch. The file carries the measurements and the two rejected alternatives.
Chapter 4 must say so beside GKT's Junyi row.

All four DKT configs are trained and verified (`dkt_assist2009`: test AUC 0.8200
on fold 0). GKT is implemented and trained on two of them — `gkt_statics2011`
0.7661 and `gkt_assist2009` 0.8258 on fold 0, both ahead of DKT by under 0.01 AUC
for 147x and 316x the training time. AKT's model arrives in
Phase 2 week 7 (docs/PLAN.md, task 2.5.5) with its three missing config files. Ablation variants for RQ1–RQ3 are generated programmatically by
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
| a `gkt` config with no `model.graph` block | GKT would fall back to an edgeless graph and report per-concept DKT numbers under a GKT heading |

## Junyi trains on a subsample

`datasets/junyi.yaml` sets `subsample_learners: 20000` and
`processed_name: junyi_sub20000`. The full 191,874-learner build stays in
`data/processed/junyi/` for Table 3.1; the subsample lives beside it, and
`scripts/train.py` refuses to start if the two disagree. Build it with:

```bash
uv run python scripts/preprocess.py  --dataset junyi --max-learners 20000
uv run python scripts/build_graph.py --dataset junyi --processed-name junyi_sub20000
```
