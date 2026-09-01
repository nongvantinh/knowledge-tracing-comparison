"""Regenerate every generated table in the report, in one command.

Chapter 3's tables come from ``data/processed/``, Chapter 4's tables and figures
from ``experiments/results/``, RQ1's position table from the per-run scores
that ``analyse_rq1.py`` saved, and the defence deck's headline numbers from the
same run files. They are separate scripts because they have
separate inputs and separate failure modes; this is the entry point that runs all
of them so nothing is forgotten before a build.

By default the RQ1 position table is rebuilt from
``experiments/results/rq1_by_position.csv`` rather than by re-scoring every
checkpoint, which needs a GPU and hours. Pass ``--rescore`` after retraining.

Safe to run mid-sweep: each exporter reports what exists so far and marks cells
that are still short of their planned run count.

Examples:
    uv run python scripts/make_report.py
    uv run python scripts/make_report.py --skip-rq1     # no GPU available
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from src.utils.paths import PROJECT_ROOT

STEPS = (
    ("Bảng 3.1 + bảng lặp lại (thống kê dữ liệu)", "make_dataset_table.py", ()),
    ("Bảng Chương 4 (chính, kiểm định, chi phí, RQ1-3, phụ lục)", "aggregate_results.py", ()),
    # --from-csv rebuilds the table from the saved per-run scores. Re-scoring
    # every checkpoint needs a GPU and hours; the layout does not.
    ("Bảng RQ1 (AUC theo vị trí bước, từ CSV)", "analyse_rq1.py", ("--from-csv",)),
    ("Hình vẽ Chương 4", "make_figures.py", ()),
    # The defence deck shows the same numbers as Chapter 4, so it is bound to
    # the same results files rather than typed by hand.
    ("Số liệu cho slide bảo vệ", "make_slide_numbers.py", ()),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-rq1",
        action="store_true",
        help="Skip the position table entirely.",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help=(
            "Re-score every checkpoint for the RQ1 position table instead of "
            "rebuilding it from the saved CSV. Needs a GPU and hours; only "
            "necessary after retraining."
        ),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    failures = []

    for title, script, extra in STEPS:
        if args.skip_rq1 and script == "analyse_rq1.py":
            print(f"[skip] {title}")
            continue
        if args.rescore and script == "analyse_rq1.py":
            extra, title = (), "Bảng RQ1 (chấm lại toàn bộ checkpoint)"
        print(f"\n=== {title} ({script}) ===", flush=True)
        completed = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / script), *extra],
            cwd=PROJECT_ROOT,
        )
        if completed.returncode != 0:
            failures.append(script)

    if failures:
        print(f"\n[fail] {', '.join(failures)} did not finish; the rest were written")
        return 1
    print("\n[ok]   every generated table is up to date; rebuild with (cd reports/latex && make)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
