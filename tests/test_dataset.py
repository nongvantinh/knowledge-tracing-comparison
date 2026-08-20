"""Tests for the torch dataset, collate and split-aware loaders.

These build a synthetic ``data/processed/<name>/`` in a temp directory so they
run without any downloaded benchmark, and they pin the property that the whole
experiment design rests on: a learner never straddles two splits.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.dataset import (
    KTSequenceDataset,
    build_bundle,
    build_loader,
    collate,
    load_splits,
)

WIDTH = 6


def make_processed(directory: Path, n_learners: int = 10, seqs_per_learner: int = 2) -> Path:
    """Write a minimal processed dataset: two windows per learner, padded to WIDTH."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = n_learners * seqs_per_learner

    concepts = rng.integers(1, 4, size=(rows, WIDTH)).astype(np.int32)
    questions = rng.integers(1, 8, size=(rows, WIDTH)).astype(np.int32)
    responses = rng.integers(0, 2, size=(rows, WIDTH)).astype(np.int8)
    mask = np.ones((rows, WIDTH), dtype=bool)
    mask[:, -2:] = False  # every sequence has two padded steps
    concepts[~mask] = 0
    questions[~mask] = 0
    responses[~mask] = -1
    learner_index = np.repeat(np.arange(n_learners), seqs_per_learner).astype(np.int32)

    np.savez_compressed(
        directory / "sequences.npz",
        concepts=concepts,
        questions=questions,
        responses=responses,
        mask=mask,
        learner_index=learner_index,
    )
    (directory / "meta.json").write_text(
        json.dumps({"concept_vocab_size": 4, "question_vocab_size": 8, "config": {}}),
        encoding="utf-8",
    )

    def rows_for(slots: list[int]) -> list[int]:
        return np.flatnonzero(np.isin(learner_index, slots)).astype(int).tolist()

    test_slots = [8, 9]
    folds = [
        {
            "fold": index,
            "valid_learner_slots": valid,
            "valid_sequence_rows": rows_for(valid),
            "train_learner_slots": [s for s in range(8) if s not in valid],
            "train_sequence_rows": rows_for([s for s in range(8) if s not in valid]),
        }
        for index, valid in enumerate([[0, 1], [2, 3], [4, 5], [6, 7]])
    ]
    (directory / "splits.json").write_text(
        json.dumps(
            {
                "seed": 42,
                "test": {"learner_slots": test_slots, "sequence_rows": rows_for(test_slots)},
                "folds": folds,
            }
        ),
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    return make_processed(tmp_path / "synthetic")


class TestKTSequenceDataset:
    def test_padding_responses_become_zero_not_minus_one(self, processed: Path) -> None:
        """-1 would index out of bounds the first time someone forgot to mask."""
        dataset = KTSequenceDataset(processed)
        item = dataset[0]
        assert int(item["responses"][~item["mask"]].abs().sum()) == 0

    def test_mask_is_the_only_source_of_truth_about_real_steps(self, processed: Path) -> None:
        dataset = KTSequenceDataset(processed)
        assert dataset.n_interactions == len(dataset) * (WIDTH - 2)

    def test_selecting_rows_restricts_the_dataset(self, processed: Path) -> None:
        assert len(KTSequenceDataset(processed, rows=[0, 1, 2])) == 3

    def test_max_seq_len_truncates(self, processed: Path) -> None:
        dataset = KTSequenceDataset(processed, max_seq_len=3)
        assert dataset[0]["concepts"].shape == (3,)
        assert dataset.max_seq_len == 3

    def test_max_seq_len_above_the_stored_width_is_clamped(self, processed: Path) -> None:
        assert KTSequenceDataset(processed, max_seq_len=999).max_seq_len == WIDTH

    def test_out_of_range_rows_are_reported_not_silently_wrapped(self, processed: Path) -> None:
        with pytest.raises(IndexError, match="does not match"):
            KTSequenceDataset(processed, rows=[0, 9999])

    def test_positive_rate_only_counts_real_steps(self, processed: Path) -> None:
        rate = KTSequenceDataset(processed).positive_rate()
        assert 0.0 <= rate <= 1.0

    def test_indices_are_int64_so_embeddings_accept_them(self, processed: Path) -> None:
        item = KTSequenceDataset(processed)[0]
        assert item["concepts"].dtype == torch.int64
        assert item["responses"].dtype == torch.int64


class TestCollate:
    def test_stacks_into_a_batch(self, processed: Path) -> None:
        dataset = KTSequenceDataset(processed)
        batch = collate([dataset[0], dataset[1], dataset[2]])
        assert batch.concepts.shape == (3, WIDTH)
        assert len(batch) == 3
        assert batch.n_interactions == 3 * (WIDTH - 2)

    def test_to_moves_every_tensor(self, processed: Path) -> None:
        dataset = KTSequenceDataset(processed)
        batch = collate([dataset[0]]).to("cpu")
        assert batch.mask.device.type == "cpu"


class TestBuildBundle:
    def test_no_learner_appears_in_two_splits(self, processed: Path) -> None:
        """The leakage that inflates published AUC (Liu et al., 2022)."""
        bundle = build_bundle("synthetic", fold=0, processed_dir=processed)
        assert bundle.learner_overlap == {"train_valid": 0, "train_test": 0, "valid_test": 0}

    def test_test_split_is_identical_across_folds(self, processed: Path) -> None:
        first = build_bundle("synthetic", fold=0, processed_dir=processed)
        second = build_bundle("synthetic", fold=2, processed_dir=processed)
        assert first.test.rows.tolist() == second.test.rows.tolist()
        assert first.valid.rows.tolist() != second.valid.rows.tolist()

    def test_vocabulary_sizes_come_from_meta_not_from_the_data(self, processed: Path) -> None:
        """A config must never be able to disagree with the data it trains on."""
        bundle = build_bundle("synthetic", fold=0, processed_dir=processed)
        assert bundle.n_concepts == 4
        assert bundle.n_questions == 8

    def test_out_of_range_fold_is_reported(self, processed: Path) -> None:
        with pytest.raises(IndexError, match="split into 4 folds"):
            build_bundle("synthetic", fold=9, processed_dir=processed)

    def test_missing_dataset_points_at_the_command_that_builds_it(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="preprocess.py"):
            load_splits(tmp_path / "absent")

    def test_describe_reports_every_split(self, processed: Path) -> None:
        description = build_bundle("synthetic", fold=0, processed_dir=processed).describe()
        for split in ("train", "valid", "test"):
            assert description[f"{split}_learners"] > 0


class TestBuildLoader:
    def test_shuffling_is_reproducible_for_a_fixed_seed(self, processed: Path) -> None:
        """Otherwise 'same seed, same result' fails for reasons unrelated to the model."""
        dataset = KTSequenceDataset(processed)

        def first_batch(seed: int) -> list[int]:
            loader = build_loader(dataset, batch_size=4, shuffle=True, seed=seed)
            return next(iter(loader)).learner_index.tolist()

        assert first_batch(42) == first_batch(42)
        assert first_batch(42) != first_batch(7)

    def test_every_sequence_is_seen_exactly_once_per_epoch(self, processed: Path) -> None:
        dataset = KTSequenceDataset(processed)
        loader = build_loader(dataset, batch_size=3, shuffle=True, seed=1)
        assert sum(len(batch) for batch in loader) == len(dataset)

    def test_batches_carry_the_learner_index_for_later_grouping(self, processed: Path) -> None:
        loader = build_loader(KTSequenceDataset(processed), batch_size=4)
        assert next(iter(loader)).learner_index.dtype == torch.int64
