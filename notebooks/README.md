# Notebooks

Exploratory work only — anything that ends up in the report must be reproducible
from `src/` and `scripts/`.

```bash
uv sync --group dev
uv run jupyter lab
```

Notebooks (Phase 1, task 1.2.3):

| Notebook | Status |
|---|---|
| `01_eda_assist2009.ipynb` | ✅ executed end to end |
| `02_eda_assist2017.ipynb` | ✅ executed end to end |
| `03_eda_statics2011.ipynb` | ✅ executed end to end |
| `04_eda_junyi.ipynb` | ✅ executed end to end |

`04_eda_junyi` is the slow one: its "raw overview" cell re-reads the 2.5 GB log
(~4-6 min, ~3 GB RAM). Every later cell reads only `data/processed/junyi/`.
It is also the only notebook with a section 5.2/5.3 — the two expert
prerequisite graphs exist for Junyi alone.

Figures are written to `reports/figures/` by `src.utils.plotting.savefig`, as both
PDF (for LaTeX) and PNG (for review).

To re-execute a notebook non-interactively:

```bash
uv run python -m ipykernel install --user --name ktc
uv run jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=ktc notebooks/01_eda_assist2009.ipynb
```
