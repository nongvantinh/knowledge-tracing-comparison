"""Evaluate a saved checkpoint on the test split.

Not implemented yet — see docs/PLAN.md (Phase 2, task 2.5.4).
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    # TODO: declare CLI arguments.
    return parser


def main() -> None:
    build_parser().parse_args()
    raise NotImplementedError("Scheduled for Phase 2, task 2.5.4 — see docs/PLAN.md.")


if __name__ == "__main__":
    main()
