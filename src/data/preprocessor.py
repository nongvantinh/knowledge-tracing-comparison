"""Cleaning, sequence building and leakage-free splitting.

Turns the canonical raw frame produced by :mod:`src.data.loader` into padded
per-learner interaction sequences that DKT, GKT and AKT all consume unchanged.

Design decisions worth recording (they affect reproducibility)
-------------------------------------------------------------
* **Rows without a concept label are dropped.** ASSISTments2009 has a large
  number of interactions whose ``skill_id`` is empty; keeping them would force
  an artificial "unknown" concept that the models would learn to predict.
* **Multi-skill items are expanded, not collapsed.** The corrected 2009 release
  encodes several skills as ``skill1_skill2``. We emit one interaction per
  skill, preserving order, which is the convention pyKT uses and what GKT needs
  to see individual concepts as graph nodes. Expansion is driven by
  :attr:`~src.data.loader.DatasetSpec.multi_skill_separator` and is *off* for
  every other benchmark: Junyi's concept ids are exercise names such as
  ``telling_time_0.5``, so splitting them on ``_`` would fabricate concepts.
* **Junyi is subsampled by learner when asked.** 25.9M interactions do not fit
  the hardware budget in ``docs/PLAN.md``; ``subsample_learners`` draws a
  uniform random sample of learners (never of interactions, which would cut
  sequences in half) and records the count in ``meta.json``.
* **Splits are by learner, never by interaction.** Splitting interactions lets
  the same learner appear in train and test, which inflates AUC. This is the
  leakage that Liu et al. (2022) identified in earlier published results.
* **Long sequences are chunked, not truncated.** A learner with 900
  interactions becomes several windows of ``max_seq_len`` rather than losing the
  tail, so that RQ1 (sequence length) measures the models and not our
  preprocessing.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import get_spec, load_raw
from src.utils.paths import PROCESSED_DIR

logger = logging.getLogger(__name__)

PAD_INDEX = 0
"""Reserved index for padding. Real concepts and questions start at 1."""


@dataclass
class PreprocessConfig:
    """Knobs that change the produced sequences; stored next to the output."""

    dataset: str
    max_seq_len: int = 200
    min_seq_len: int = 3
    expand_multi_skill: bool = True
    multi_skill_separator: str | None = None
    drop_missing_concept: bool = True
    subsample_learners: int | None = None
    chunk_long_sequences: bool = True
    test_ratio: float = 0.2
    n_folds: int = 5
    seed: int = 42


@dataclass
class Vocab:
    """Maps raw string ids to contiguous indices starting at 1."""

    name: str
    mapping: dict[str, int] = field(default_factory=dict)

    def fit(self, values: pd.Series) -> Vocab:
        unique = sorted(set(values.dropna().astype(str)))
        self.mapping = {value: index for index, value in enumerate(unique, start=1)}
        return self

    def transform(self, values: pd.Series) -> pd.Series:
        return values.astype(str).map(self.mapping).astype("Int64")

    @property
    def size(self) -> int:
        """Vocabulary size including the padding slot."""
        return len(self.mapping) + 1

    def __len__(self) -> int:
        return len(self.mapping)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def clean(frame: pd.DataFrame, config: PreprocessConfig) -> pd.DataFrame:
    """Drop unusable rows and expand multi-skill interactions.

    Returns a frame with the same columns as the input, sorted by
    ``(learner_id, order)``.
    """
    initial = len(frame)
    report: dict[str, int] = {}

    frame = frame[frame["response"].isin([0, 1])]
    report["dropped_bad_response"] = initial - len(frame)

    if config.drop_missing_concept:
        before = len(frame)
        frame = frame[frame["concept_id"].notna() & (frame["concept_id"].str.len() > 0)]
        report["dropped_missing_concept"] = before - len(frame)

    before = len(frame)
    frame = frame[frame["order"].notna()]
    report["dropped_missing_order"] = before - len(frame)

    if config.expand_multi_skill and config.multi_skill_separator:
        before = len(frame)
        frame = _expand_multi_skill(frame, config.multi_skill_separator)
        report["rows_added_by_multi_skill"] = len(frame) - before

    frame = frame.sort_values(["learner_id", "order"], kind="stable").reset_index(drop=True)

    logger.info("cleaning: %s -> %s rows | %s", initial, len(frame), report)
    frame.attrs["cleaning_report"] = report
    return frame


def _expand_multi_skill(frame: pd.DataFrame, separator: str) -> pd.DataFrame:
    """Emit one row per skill for items tagged with several skills.

    ASSISTments2009 stores these as ``skill1_skill2``. Skill ids in that release
    are numeric, so splitting on ``_`` is unambiguous.
    """
    has_multi = frame["concept_id"].str.contains(separator, regex=False, na=False)
    if not has_multi.any():
        return frame
    single = frame[~has_multi]
    multi = frame[has_multi].copy()
    multi["concept_id"] = multi["concept_id"].str.split(separator)
    multi = multi.explode("concept_id", ignore_index=True)
    multi["concept_id"] = multi["concept_id"].astype("string")
    multi = multi[multi["concept_id"].str.len() > 0]
    logger.info("expanded %s multi-skill rows into %s rows", int(has_multi.sum()), len(multi))
    return pd.concat([single, multi], ignore_index=True)


# ---------------------------------------------------------------------------
# Sequence building
# ---------------------------------------------------------------------------


@dataclass
class SequenceBundle:
    """Padded sequences plus the metadata needed to interpret them."""

    concepts: np.ndarray  # (n_sequences, max_seq_len) int32, PAD_INDEX padded
    questions: np.ndarray  # (n_sequences, max_seq_len) int32
    responses: np.ndarray  # (n_sequences, max_seq_len) int8, -1 where padded
    mask: np.ndarray  # (n_sequences, max_seq_len) bool, True = real interaction
    learner_index: np.ndarray  # (n_sequences,) int32 -> row in learner_ids
    learner_ids: np.ndarray  # (n_learners,) str
    concept_vocab: Vocab
    question_vocab: Vocab
    config: PreprocessConfig

    @property
    def n_sequences(self) -> int:
        return int(self.concepts.shape[0])

    @property
    def n_interactions(self) -> int:
        return int(self.mask.sum())

    def lengths(self) -> np.ndarray:
        """Number of real interactions per sequence."""
        return self.mask.sum(axis=1).astype(np.int32)


def build_sequences(frame: pd.DataFrame, config: PreprocessConfig) -> SequenceBundle:
    """Group a cleaned frame into padded fixed-width sequences."""
    concept_vocab = Vocab("concept").fit(frame["concept_id"])
    question_vocab = Vocab("question").fit(frame["question_id"])

    frame = frame.assign(
        concept_index=concept_vocab.transform(frame["concept_id"]).fillna(PAD_INDEX),
        question_index=question_vocab.transform(frame["question_id"]).fillna(PAD_INDEX),
    )

    learner_ids: list[str] = []
    concept_rows: list[np.ndarray] = []
    question_rows: list[np.ndarray] = []
    response_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    owner_rows: list[int] = []

    width = config.max_seq_len
    for learner_id, group in frame.groupby("learner_id", sort=True):
        concepts = group["concept_index"].to_numpy(dtype=np.int32)
        questions = group["question_index"].to_numpy(dtype=np.int32)
        responses = group["response"].to_numpy(dtype=np.int8)

        if len(concepts) < config.min_seq_len:
            continue

        learner_slot = len(learner_ids)
        learner_ids.append(str(learner_id))

        windows = _windows(len(concepts), width, config.chunk_long_sequences)
        for start, stop in windows:
            length = stop - start
            if length < config.min_seq_len:
                continue
            concept_row = np.full(width, PAD_INDEX, dtype=np.int32)
            question_row = np.full(width, PAD_INDEX, dtype=np.int32)
            response_row = np.full(width, -1, dtype=np.int8)
            mask_row = np.zeros(width, dtype=bool)

            concept_row[:length] = concepts[start:stop]
            question_row[:length] = questions[start:stop]
            response_row[:length] = responses[start:stop]
            mask_row[:length] = True

            concept_rows.append(concept_row)
            question_rows.append(question_row)
            response_rows.append(response_row)
            mask_rows.append(mask_row)
            owner_rows.append(learner_slot)

    if not concept_rows:
        raise ValueError(
            f"No sequence reached min_seq_len={config.min_seq_len}; check the cleaning step."
        )

    bundle = SequenceBundle(
        concepts=np.stack(concept_rows),
        questions=np.stack(question_rows),
        responses=np.stack(response_rows),
        mask=np.stack(mask_rows),
        learner_index=np.asarray(owner_rows, dtype=np.int32),
        learner_ids=np.asarray(learner_ids, dtype=object),
        concept_vocab=concept_vocab,
        question_vocab=question_vocab,
        config=config,
    )
    logger.info(
        "built %s sequences from %s learners (%s interactions, %s concepts, %s questions)",
        bundle.n_sequences,
        len(learner_ids),
        bundle.n_interactions,
        len(concept_vocab),
        len(question_vocab),
    )
    return bundle


def _windows(length: int, width: int, chunk: bool) -> list[tuple[int, int]]:
    """Split ``[0, length)`` into windows of at most ``width``."""
    if length <= width:
        return [(0, length)]
    if not chunk:
        return [(0, width)]
    return [(start, min(start + width, length)) for start in range(0, length, width)]


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def split_by_learner(bundle: SequenceBundle, config: PreprocessConfig) -> dict[str, object]:
    """Partition learners (not interactions) into test and k training folds.

    Returns a JSON-serialisable dict with learner slots and the sequence rows
    that belong to each split, so that no learner can straddle two splits.
    """
    rng = np.random.default_rng(config.seed)
    n_learners = len(bundle.learner_ids)
    order = rng.permutation(n_learners)

    n_test = max(1, int(round(n_learners * config.test_ratio)))
    test_learners = np.sort(order[:n_test])
    train_learners = order[n_test:]

    folds = np.array_split(train_learners, config.n_folds)
    splits: dict[str, object] = {
        "seed": config.seed,
        "test_ratio": config.test_ratio,
        "n_folds": config.n_folds,
        "test": {
            "learner_slots": test_learners.tolist(),
            "sequence_rows": _rows_for(bundle, test_learners),
        },
        "folds": [
            {
                "fold": index,
                "valid_learner_slots": np.sort(fold).tolist(),
                "valid_sequence_rows": _rows_for(bundle, fold),
                "train_learner_slots": np.sort(
                    np.concatenate([f for j, f in enumerate(folds) if j != index])
                ).tolist(),
                "train_sequence_rows": _rows_for(
                    bundle, np.concatenate([f for j, f in enumerate(folds) if j != index])
                ),
            }
            for index, fold in enumerate(folds)
        ],
    }
    return splits


def _rows_for(bundle: SequenceBundle, learner_slots: np.ndarray) -> list[int]:
    """Sequence row indices owned by the given learner slots."""
    wanted = np.isin(bundle.learner_index, learner_slots)
    return np.flatnonzero(wanted).astype(int).tolist()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save(bundle: SequenceBundle, splits: dict[str, object], out_dir: Path) -> Path:
    """Write sequences, splits and metadata to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_dir / "sequences.npz",
        concepts=bundle.concepts,
        questions=bundle.questions,
        responses=bundle.responses,
        mask=bundle.mask,
        learner_index=bundle.learner_index,
    )
    (out_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    (out_dir / "concept_vocab.json").write_text(
        json.dumps(bundle.concept_vocab.mapping), encoding="utf-8"
    )
    (out_dir / "question_vocab.json").write_text(
        json.dumps(bundle.question_vocab.mapping), encoding="utf-8"
    )

    lengths = bundle.lengths()
    meta = {
        "dataset": bundle.config.dataset,
        "config": asdict(bundle.config),
        "n_learners": int(len(bundle.learner_ids)),
        "n_sequences": bundle.n_sequences,
        "n_interactions": bundle.n_interactions,
        "n_concepts": len(bundle.concept_vocab),
        "n_questions": len(bundle.question_vocab),
        "concept_vocab_size": bundle.concept_vocab.size,
        "question_vocab_size": bundle.question_vocab.size,
        "pad_index": PAD_INDEX,
        "correct_rate": float(bundle.responses[bundle.mask].mean()),
        "seq_len_mean": float(lengths.mean()),
        "seq_len_median": float(np.median(lengths)),
        "seq_len_max": int(lengths.max()),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("wrote processed dataset to %s", out_dir)
    return out_dir


def subsample(frame: pd.DataFrame, config: PreprocessConfig) -> pd.DataFrame:
    """Keep a uniform random sample of ``subsample_learners`` learners.

    Sampling learners rather than interactions is what keeps the result a valid
    knowledge-tracing corpus: dropping individual interactions would silently
    shorten every sequence and change exactly the variable RQ1 measures.
    """
    if not config.subsample_learners:
        return frame
    learners = frame["learner_id"].drop_duplicates().to_numpy()
    if len(learners) <= config.subsample_learners:
        logger.info(
            "subsample: %s learners requested but only %s present, keeping all",
            config.subsample_learners,
            len(learners),
        )
        return frame
    rng = np.random.default_rng(config.seed)
    keep = rng.choice(learners, size=config.subsample_learners, replace=False)
    sampled = frame[frame["learner_id"].isin(set(keep))]
    logger.info(
        "subsample: %s of %s learners (%.1f%%), %s of %s interactions (%.1f%%)",
        config.subsample_learners,
        len(learners),
        100 * config.subsample_learners / len(learners),
        len(sampled),
        len(frame),
        100 * len(sampled) / len(frame),
    )
    return sampled


def output_name(config: PreprocessConfig) -> str:
    """Directory name under ``data/processed/`` for this configuration.

    A subsampled build gets its own directory rather than overwriting the full
    one. Both are wanted at once on Junyi: the full corpus is what Table 3.1
    describes, while training runs on the subsample, and a single directory
    would force one to silently replace the other.
    """
    if config.subsample_learners:
        return f"{config.dataset}_sub{config.subsample_learners}"
    return config.dataset


def run(dataset: str, config: PreprocessConfig | None = None) -> Path:
    """End-to-end preprocessing for one dataset: load, subsample, clean, build, split, save."""
    config = config or PreprocessConfig(dataset=dataset)
    if config.dataset != dataset:
        raise ValueError(f"config.dataset={config.dataset!r} does not match dataset={dataset!r}")
    spec = get_spec(dataset)  # fail fast on an unknown key
    if config.multi_skill_separator is None:
        config.multi_skill_separator = spec.multi_skill_separator

    frame = clean(subsample(load_raw(dataset), config), config)
    bundle = build_sequences(frame, config)
    splits = split_by_learner(bundle, config)
    return save(bundle, splits, PROCESSED_DIR / output_name(config))
