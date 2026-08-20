"""Build knowledge-concept graphs (dense / transition / prerequisite) for GKT.

Requires the dataset to have been preprocessed first. Writes graph_<type>.npz
and graph_stats.json into data/processed/<dataset>/.

Examples:
    uv run python scripts/build_graph.py --dataset assist2009
    uv run python scripts/build_graph.py --dataset junyi --prereq-threshold 0.6
"""

from __future__ import annotations

import argparse
import logging

from src.data.graph_builder import build_all
from src.data.loader import DATASETS, get_spec
from src.utils.paths import PROCESSED_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=[*sorted(DATASETS), "all"])
    parser.add_argument(
        "--processed-name",
        help=(
            "Directory under data/processed/ to build graphs in. Defaults to the dataset "
            "key; pass e.g. junyi_sub20000 to target a subsampled build."
        ),
    )
    parser.add_argument(
        "--exercise-table",
        default="junyi_Exercise_table.csv",
        help="Expert knowledge map inside data/raw/<dataset>/ (Junyi only).",
    )
    parser.add_argument(
        "--annotation-files",
        nargs="*",
        default=[
            "relationship_annotation_training.csv",
            "relationship_annotation_testing.csv",
        ],
        help=(
            "Crowd prerequisite annotation files inside data/raw/<dataset>/ (Junyi only). "
            "Merged into one graph: the train/test split belongs to the original paper's "
            "relationship-prediction task, and here the annotations are input, not labels."
        ),
    )
    parser.add_argument(
        "--prereq-threshold",
        type=float,
        default=0.5,
        help="Minimum annotation score, on a [0, 1] scale, for a crowd-annotated edge.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    keys = sorted(DATASETS) if args.dataset == "all" else [args.dataset]
    failures = 0

    if args.processed_name and len(keys) > 1:
        print("[fail] --processed-name applies to a single --dataset, not 'all'.")
        return 2

    for key in keys:
        processed_dir = PROCESSED_DIR / (args.processed_name or key)
        if not (processed_dir / "meta.json").exists():
            print(
                f"[skip] {key}: not preprocessed yet. "
                f"Run: uv run python scripts/preprocess.py --dataset {key}"
            )
            failures += 1
            continue

        spec = get_spec(key)
        summaries = build_all(
            processed_dir,
            annotation_paths=(
                [spec.raw_dir / name for name in args.annotation_files]
                if spec.has_expert_graph
                else []
            ),
            exercise_table_path=(
                spec.raw_dir / args.exercise_table if spec.has_expert_graph else None
            ),
            prerequisite_threshold=args.prereq_threshold,
        )
        for name, stats in summaries.items():
            print(
                f"[ok]   {key}/{name}: {int(stats['n_edges'])} edges, "
                f"density={stats['density']:.4f}, "
                f"mean out-degree={stats['out_degree_mean']:.1f}, "
                f"isolated={int(stats['isolated_nodes'])}"
            )

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
