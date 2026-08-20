"""Download raw Knowledge Tracing benchmark datasets into data/raw/.

Only ASSISTments2009 can be fetched without credentials. The other three
benchmarks are gated (sign-up form or CMU DataShop account); for those this
script prints the exact manual steps instead of failing silently.

Examples:
    uv run python scripts/download_data.py --status      # --check is an alias
    uv run python scripts/download_data.py --check
    uv run python scripts/download_data.py --dataset assist2009
    uv run python scripts/download_data.py --dataset all
"""

from __future__ import annotations

import argparse
import logging
import sys

from src.data.loader import (
    DATASETS,
    ManualDownloadRequired,
    availability,
    check_datasets,
    download,
    sha256sum,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="all",
        choices=[*sorted(DATASETS), "all"],
        help="Dataset key, or 'all' (default: all).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    parser.add_argument(
        "--status",
        action="store_true",
        help="Only report which datasets are ready, download nothing.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Inspect every expected raw file: presence, SHA256, row count.",
    )
    parser.add_argument("--timeout", type=int, default=120, help="Socket timeout in seconds.")
    return parser


def _print_check_report() -> int:
    inventory = check_datasets()
    display = inventory[["dataset", "file", "present", "size_mib", "rows", "sha256"]].copy()
    print(display.to_string(index=False))

    ready = availability()
    complete = int(ready["ready"].sum())
    print(f"\nDatasets ready: {complete}/{len(ready)}")
    for _, row in ready.iterrows():
        mark = "ok" if row["ready"] else "missing"
        print(
            f"  [{mark:>7}] {row['dataset']}: "
            f"{row['files_present']}/{row['files_expected']} file(s)"
        )
    return 0 if complete == len(ready) else 1


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.check:
        return _print_check_report()

    if args.status:
        print(availability().to_string(index=False))
        return 0

    keys = sorted(DATASETS) if args.dataset == "all" else [args.dataset]
    gated: list[tuple[str, str]] = []

    for key in keys:
        spec = DATASETS[key]
        try:
            raw_dir = download(key, force=args.force, timeout=args.timeout)
        except ManualDownloadRequired as error:
            gated.append((key, str(error)))
            continue
        primary = raw_dir / spec.primary_file
        print(f"[ok]   {key}: {primary} ({primary.stat().st_size / 2**20:.1f} MiB)")
        print(f"       sha256 {sha256sum(primary)}")

    for key, message in gated:
        print(f"\n[manual] {key}\n{message}", file=sys.stderr)

    print("\n" + availability().to_string(index=False))
    return 1 if gated else 0


if __name__ == "__main__":
    raise SystemExit(main())
