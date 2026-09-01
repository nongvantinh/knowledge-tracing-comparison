"""Aggregate experiments/results/ into the LaTeX tables Chapter 4 inputs.

Safe to run at any point during a sweep: it reports what has finished so far and
marks cells that are still short of the planned seed x fold count, so a partial
matrix reads as partial instead of as a result.

Examples:
    uv run python scripts/aggregate_results.py
    uv run python scripts/aggregate_results.py --print
    uv run python scripts/aggregate_results.py --coverage
"""

from __future__ import annotations

import argparse

import pandas as pd

from src.analysis.results import (
    cost_table_latex,
    coverage,
    export,
    load_runs,
    main_results_latex,
    summarise,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--print",
        dest="print_only",
        action="store_true",
        help="Write nothing; print the tables to stdout instead.",
    )
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Print how many runs of the matrix are finished, then exit.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    runs = load_runs()
    if runs.empty:
        print("[fail] no finished run found. Run: scripts/run_experiment_matrix.py")
        return 1

    if args.coverage:
        print(f"{len(runs)} finished run(s)\n")
        print(coverage(runs).to_string())
        return 0

    summary = summarise(runs)
    if args.print_only:
        print(main_results_latex(summary))
        print(cost_table_latex(summary))
        return 0

    with pd.option_context("display.width", 200, "display.max_columns", 40):
        # `tag` belongs in this list: without it a main-matrix cell and an RQ
        # variant of the same model and dataset print as two identical-looking
        # rows with different n, which reads as a bug in the aggregation.
        columns = [
            "model",
            "dataset",
            "tag",
            "n",
            "test_auc_mean",
            "test_auc_std",
            "test_acc_mean",
        ]
        print(summary[[column for column in columns if column in summary]].to_string(index=False))

    written = export()
    print("\n[ok]   " + "\n       ".join(str(path) for path in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
