"""PyTorch dataset and loaders over the preprocessed sequences.

:mod:`src.data.preprocessor` writes padded arrays and a learner-level split;
this module turns them into ``DataLoader``s without ever re-deriving either.
That separation is the point: the split lives in ``splits.json``, so a training
run cannot accidentally invent its own and leak a learner across folds.

Every batch is a :class:`KTBatch` with the same fields whatever the model, so
DKT, GKT and AKT consume the loader unchanged (docs/PLAN.md, task 1.3.4).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.utils.paths import PROCESSED_DIR
from src.utils.seed import generator, seed_worker

logger = logging.getLogger(__name__)

PAD_INDEX = 0
"""Mirrors :data:`src.data.preprocessor.PAD_INDEX`; index 0 is never a concept."""


@dataclass
class KTBatch:
    """One batch of learner sequences.

    Attributes:
        concepts: ``(B, L)`` int64 concept indices, ``PAD_INDEX`` where padded.
        questions: ``(B, L)`` int64 question indices, ``PAD_INDEX`` where padded.
        responses: ``(B, L)`` int64 in ``{0, 1}``; **zero** where padded, so the
            tensor is safe to embed. ``mask`` is the only source of truth about
            which steps are real -- the preprocessor's ``-1`` sentinel is
            deliberately not carried into torch, where it would index out of
            bounds the first time someone forgot to mask.
        mask: ``(B, L)`` bool, ``True`` on real interactions.
        learner_index: ``(B,)`` int64 row into the split's learner table; kept so
            per-learner analyses (cold start, RQ1 by length) can group
            predictions after the fact.
    """

    concepts: torch.Tensor
    questions: torch.Tensor
    responses: torch.Tensor
    mask: torch.Tensor
    learner_index: torch.Tensor

    def to(self, device: torch.device | str) -> KTBatch:
        """Move every tensor to ``device``, returning a new batch."""
        return KTBatch(
            concepts=self.concepts.to(device, non_blocking=True),
            questions=self.questions.to(device, non_blocking=True),
            responses=self.responses.to(device, non_blocking=True),
            mask=self.mask.to(device, non_blocking=True),
            learner_index=self.learner_index.to(device, non_blocking=True),
        )

    def __len__(self) -> int:
        return int(self.concepts.shape[0])

    @property
    def n_interactions(self) -> int:
        return int(self.mask.sum())


class KTSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    """Rows of ``sequences.npz`` restricted to one split.

    Args:
        processed_dir: ``data/processed/<dataset>/``.
        rows: Sequence row indices belonging to this split. ``None`` uses all
            rows, which is correct only for inspection, never for training.
        max_seq_len: Truncate to this width. ``None`` keeps the stored width.
            Lowering it is how RQ1 sweeps sequence length without re-running
            preprocessing.
    """

    def __init__(
        self,
        processed_dir: Path,
        rows: list[int] | np.ndarray | None = None,
        *,
        max_seq_len: int | None = None,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        with np.load(self.processed_dir / "sequences.npz") as payload:
            concepts = payload["concepts"]
            questions = payload["questions"]
            responses = payload["responses"]
            mask = payload["mask"]
            learner_index = payload["learner_index"]

        selected = np.arange(len(concepts)) if rows is None else np.asarray(rows, dtype=np.int64)
        if selected.size and (selected.min() < 0 or selected.max() >= len(concepts)):
            raise IndexError(
                f"split references sequence rows outside 0..{len(concepts) - 1}; "
                f"{self.processed_dir / 'splits.json'} does not match "
                f"{self.processed_dir / 'sequences.npz'}"
            )

        width = concepts.shape[1] if max_seq_len is None else min(max_seq_len, concepts.shape[1])
        self.rows = selected
        self.concepts = concepts[selected, :width]
        self.questions = questions[selected, :width]
        self.mask = mask[selected, :width]
        # Padding carries -1 in the stored array; clamp it away and let `mask`
        # carry the information instead.
        self.responses = np.where(self.mask, responses[selected, :width], 0).astype(np.int64)
        self.learner_index = learner_index[selected]
        self.max_seq_len = width

    def __len__(self) -> int:
        return int(self.concepts.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "concepts": torch.from_numpy(self.concepts[index].astype(np.int64)),
            "questions": torch.from_numpy(self.questions[index].astype(np.int64)),
            "responses": torch.from_numpy(self.responses[index]),
            "mask": torch.from_numpy(self.mask[index]),
            "learner_index": torch.tensor(int(self.learner_index[index]), dtype=torch.int64),
        }

    @property
    def n_interactions(self) -> int:
        return int(self.mask.sum())

    @property
    def n_learners(self) -> int:
        return int(np.unique(self.learner_index).size)

    def positive_rate(self) -> float:
        """Share of correct answers -- the majority-class baseline's ceiling."""
        return float(self.responses[self.mask].mean()) if self.n_interactions else float("nan")


def collate(items: list[dict[str, torch.Tensor]]) -> KTBatch:
    """Stack per-sequence dicts into a :class:`KTBatch`.

    Sequences are already padded to a fixed width by the preprocessor, so this
    is a stack rather than a ragged collate.
    """
    return KTBatch(
        concepts=torch.stack([item["concepts"] for item in items]),
        questions=torch.stack([item["questions"] for item in items]),
        responses=torch.stack([item["responses"] for item in items]),
        mask=torch.stack([item["mask"] for item in items]),
        learner_index=torch.stack([item["learner_index"] for item in items]),
    )


# ---------------------------------------------------------------------------
# Split-aware construction
# ---------------------------------------------------------------------------


@dataclass
class DatasetBundle:
    """Everything a trainer needs about one dataset and one fold."""

    dataset: str
    fold: int
    processed_dir: Path
    train: KTSequenceDataset
    valid: KTSequenceDataset
    test: KTSequenceDataset
    meta: dict

    @property
    def n_concepts(self) -> int:
        """Concept vocabulary size *including* the padding slot."""
        return int(self.meta["concept_vocab_size"])

    @property
    def n_questions(self) -> int:
        """Question vocabulary size *including* the padding slot."""
        return int(self.meta["question_vocab_size"])

    @cached_property
    def learner_overlap(self) -> dict[str, int]:
        """Learners shared between splits. Every value must be zero."""
        train, valid, test = (
            set(np.unique(split.learner_index).tolist())
            for split in (self.train, self.valid, self.test)
        )
        return {
            "train_valid": len(train & valid),
            "train_test": len(train & test),
            "valid_test": len(valid & test),
        }

    def describe(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "fold": self.fold,
            "n_concepts": self.n_concepts,
            "n_questions": self.n_questions,
            **{
                f"{name}_{field}": value
                for name, split in (
                    ("train", self.train),
                    ("valid", self.valid),
                    ("test", self.test),
                )
                for field, value in (
                    ("sequences", len(split)),
                    ("interactions", split.n_interactions),
                    ("learners", split.n_learners),
                )
            },
        }


def load_splits(processed_dir: Path) -> dict:
    """Read ``splits.json`` for a preprocessed dataset."""
    path = Path(processed_dir) / "splits.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Run: uv run python scripts/preprocess.py "
            f"--dataset {Path(processed_dir).name}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def build_bundle(
    dataset: str,
    fold: int = 0,
    *,
    processed_dir: Path | None = None,
    max_seq_len: int | None = None,
) -> DatasetBundle:
    """Assemble train / valid / test datasets for one cross-validation fold.

    The test split is the same held-out learners for every fold; only train and
    valid rotate. Reading all three from ``splits.json`` rather than re-deriving
    them is what guarantees the no-leakage property the tests assert.

    Raises:
        FileNotFoundError: If the dataset has not been preprocessed.
        IndexError: If ``fold`` is out of range for the stored split.
    """
    directory = Path(processed_dir) if processed_dir else PROCESSED_DIR / dataset
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    splits = load_splits(directory)

    folds = splits["folds"]
    if not 0 <= fold < len(folds):
        raise IndexError(f"fold {fold} out of range: {dataset} was split into {len(folds)} folds")
    chosen = folds[fold]

    bundle = DatasetBundle(
        dataset=dataset,
        fold=fold,
        processed_dir=directory,
        train=KTSequenceDataset(directory, chosen["train_sequence_rows"], max_seq_len=max_seq_len),
        valid=KTSequenceDataset(directory, chosen["valid_sequence_rows"], max_seq_len=max_seq_len),
        test=KTSequenceDataset(directory, splits["test"]["sequence_rows"], max_seq_len=max_seq_len),
        meta=meta,
    )
    logger.info("loaded %s", bundle.describe())
    return bundle


def build_loader(
    dataset: KTSequenceDataset,
    *,
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool | None = None,
) -> DataLoader[KTBatch]:
    """Wrap a split in a reproducible ``DataLoader``.

    Shuffling and worker seeding both derive from ``seed`` so that two runs with
    the same seed see batches in the same order -- otherwise "same seed, same
    result" (task 2.5.3) fails for reasons that have nothing to do with the model.
    """
    # torch's stubs tie a DataLoader's element type to the Dataset's, which
    # cannot express a collate_fn that changes the type (dict -> KTBatch).
    return DataLoader(
        dataset,  # type: ignore[arg-type]
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate,
        generator=generator(seed) if shuffle else None,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
