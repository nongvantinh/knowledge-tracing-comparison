"""Aggregate experiments/results into LaTeX tables and figures.

Not implemented yet — see docs/PLAN.md (Phase 3, task 3.3.8).
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    # TODO: declare CLI arguments.
    return parser


def main() -> None:
    build_parser().parse_args()
    raise NotImplementedError("Scheduled for Phase 3, task 3.3.8 — see docs/PLAN.md.")


if __name__ == "__main__":
    main()
