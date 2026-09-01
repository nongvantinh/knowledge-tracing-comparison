"""Emit the headline numbers of the defence deck as LaTeX macros.

The report has a rule that no number in it is typed by hand
(``docs/PLAN.md``, Appendix B, item 4). The defence slides are a second
artefact showing the same numbers, so the rule has to reach them too --- a deck
whose numbers were copied by hand goes stale the first time the matrix is
re-run, and it goes stale *silently*, which is the worst way for a number in a
presentation to be wrong.

Every quantitative claim in ``reports/slides/slides.tex`` therefore comes either
from a figure that ``make_figures.py`` generated or from a macro defined here.
The macros are named ``\slideXxx`` and are read from ``all_runs.csv``, the same
file Chapter 4's tables come from.

Example:
    uv run python scripts/make_slide_numbers.py
"""

from __future__ import annotations

import sys

import pandas as pd

from src.analysis.results import load_runs, paired_comparisons
from src.utils.format import vi_number
from src.utils.paths import PROJECT_ROOT

SLIDES_DIR = PROJECT_ROOT / "reports" / "slides"
OUTPUT = SLIDES_DIR / "numbers.tex"

#: Datasets in the order the deck presents them.
DATASETS = ("assist2009", "assist2017", "statics2011", "junyi")

#: Macro-name fragment per dataset. TeX macro names cannot contain digits, so
#: the dataset keys have to be spelled out rather than reused verbatim.
MACRO_NAME = {
    "assist2009": "AsA",
    "assist2017": "AsB",
    "statics2011": "Sta",
    "junyi": "Jun",
}


def _main_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Only the main matrix: variant runs answer a different question."""
    return runs[runs["tag"].isna() | (runs["tag"] == "")]


def _macro(name: str, value: str) -> str:
    return rf"\newcommand{{\slide{name}}}{{{value}}}"


def build() -> str:
    runs = _main_runs(load_runs())
    lines = [
        "% Sinh tự động bằng scripts/make_slide_numbers.py — không sửa tay.",
        "% Mọi con số trong slide đến từ đây hoặc từ hình do make_figures.py sinh.",
        "",
        _macro("NRuns", vi_number(len(load_runs()))),
        _macro("NHours", vi_number(load_runs()["total_seconds"].sum() / 3600, 0)),
    ]

    # -- AUC theo (mô hình, bộ dữ liệu) ---------------------------------------
    for dataset in DATASETS:
        subset = runs[runs["dataset"] == dataset]
        for model in ("dkt", "gkt", "akt"):
            cell = subset[subset["model"] == model]
            name = f"Auc{model.upper()}{MACRO_NAME[dataset]}"
            value = vi_number(cell["test_auc"].mean(), 4) if len(cell) else "--"
            lines.append(_macro(name, value))
        baseline = subset["baseline"]
        lines.append(
            _macro(
                f"Base{MACRO_NAME[dataset]}",
                vi_number(baseline.mean(), 4) if len(baseline) else "--",
            )
        )

    # -- AKT so với DKT: chênh lệch, hệ số ảnh hưởng, ý nghĩa -----------------
    comparisons = paired_comparisons()
    for _, row in comparisons.iterrows():
        label = MACRO_NAME.get(row["dataset"])
        if label is None:
            continue
        lines.append(_macro(f"Delta{label}", vi_number(row["mean_diff"], 4)))
        lines.append(_macro(f"Dz{label}", vi_number(row["effect"], 2)))

    deltas = comparisons["mean_diff"]
    lines += [
        _macro("DeltaMin", vi_number(deltas.min(), 4)),
        _macro("DeltaMax", vi_number(deltas.max(), 4)),
        _macro("DeltaRatio", vi_number(deltas.max() / deltas.min(), 1)),
    ]

    # -- Chi phí: ba trục, lấy trên ASSISTments2009 --------------------------
    reference = runs[runs["dataset"] == "assist2009"]
    for model in ("dkt", "gkt", "akt"):
        cell = reference[reference["model"] == model]
        upper = model.upper()
        lines += [
            _macro(f"Par{upper}", vi_number(cell["n_parameters"].iloc[0])),
            _macro(f"Sec{upper}", vi_number(cell["seconds_per_epoch"].mean(), 2)),
            _macro(f"Mem{upper}", vi_number(cell["peak_memory_mib"].mean(), 0)),
        ]

    akt = reference[reference["model"] == "akt"]
    gkt = reference[reference["model"] == "gkt"]
    lines += [
        _macro(
            "ParRatio",
            vi_number(akt["n_parameters"].iloc[0] / gkt["n_parameters"].iloc[0], 0),
        ),
        _macro(
            "SecRatio",
            vi_number(gkt["seconds_per_epoch"].mean() / akt["seconds_per_epoch"].mean(), 0),
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(build(), encoding="utf-8")
    print(f"[ok]   {OUTPUT.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
