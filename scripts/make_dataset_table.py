"""Export the dataset comparison as a LaTeX table (Table 3.1 of the report).

Reads data/processed/<dataset>/ for every preprocessed benchmark and writes
reports/latex/tables/dataset_stats.tex, which Chapter 3 \\input's. Re-run this
after any change to preprocessing so the report cannot drift from the data.

Examples:
    uv run python scripts/make_dataset_table.py
    uv run python scripts/make_dataset_table.py --print
"""

from __future__ import annotations

import argparse
import logging

from src.analysis.eda import compare, dataset_table_latex, export_dataset_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--print",
        dest="print_only",
        action="store_true",
        help="Write nothing; print the table to stdout instead.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    frame = compare()
    if frame.empty:
        print("[fail] no preprocessed dataset found. Run: scripts/preprocess.py --dataset all")
        return 1

    if args.print_only:
        print(dataset_table_latex(frame))
        return 0

    path = export_dataset_table()
    print(f"[ok]   {len(frame)} dataset(s) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
