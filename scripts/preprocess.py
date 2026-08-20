"""Turn raw interaction logs into padded learner sequences in data/processed/.

Writes sequences.npz, splits.json, concept_vocab.json, question_vocab.json and
meta.json under data/processed/<dataset>/.

Examples:
    uv run python scripts/preprocess.py --dataset assist2009
    uv run python scripts/preprocess.py --dataset assist2009 --max-seq-len 500
    uv run python scripts/preprocess.py --dataset junyi --max-learners 20000
"""

from __future__ import annotations

import argparse
import json
import logging

from src.data.loader import DATASETS, DatasetNotDownloaded
from src.data.preprocessor import PreprocessConfig, run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=[*sorted(DATASETS), "all"])
    parser.add_argument("--max-seq-len", type=int, default=200)
    parser.add_argument("--min-seq-len", type=int, default=3)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-learners",
        type=int,
        default=None,
        help=(
            "Keep a random sample of this many learners. Junyi ships 247,606 of them "
            "(25.9M interactions); a sample keeps the corpus within the hardware budget "
            "recorded in docs/PLAN.md."
        ),
    )
    parser.add_argument(
        "--no-expand-multi-skill",
        action="store_true",
        help="Keep 'skill1_skill2' as a single composite concept.",
    )
    parser.add_argument(
        "--no-chunk",
        action="store_true",
        help="Truncate long sequences instead of splitting them into windows.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    keys = sorted(DATASETS) if args.dataset == "all" else [args.dataset]
    failures = 0

    for key in keys:
        config = PreprocessConfig(
            dataset=key,
            max_seq_len=args.max_seq_len,
            min_seq_len=args.min_seq_len,
            expand_multi_skill=not args.no_expand_multi_skill,
            chunk_long_sequences=not args.no_chunk,
            subsample_learners=args.max_learners,
            test_ratio=args.test_ratio,
            n_folds=args.n_folds,
            seed=args.seed,
        )
        try:
            out_dir = run(key, config)
        except DatasetNotDownloaded as error:
            print(f"[skip] {key}: {error}")
            failures += 1
            continue
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        print(
            f"[ok]   {key}: {meta['n_sequences']} sequences, "
            f"{meta['n_interactions']} interactions, "
            f"{meta['n_concepts']} concepts, {meta['n_questions']} questions -> {out_dir}"
        )

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
