"""Tests for cleaning, sequence building and leakage-free splitting.

These run on synthetic frames so they do not need any downloaded benchmark.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessor import (
    PAD_INDEX,
    PreprocessConfig,
    Vocab,
    build_sequences,
    clean,
    split_by_learner,
    subsample,
)


def make_frame(rows: list[tuple[str, str, str, int, int]]) -> pd.DataFrame:
    """Build a canonical raw frame from (learner, question, concept, response, order)."""
    frame = pd.DataFrame(
        rows, columns=["learner_id", "question_id", "concept_id", "response", "order"]
    )
    frame["timestamp"] = pd.NA
    for column in ("learner_id", "question_id", "concept_id"):
        frame[column] = frame[column].astype("string")
    return frame


@pytest.fixture
def config() -> PreprocessConfig:
    return PreprocessConfig(
        dataset="synthetic",
        max_seq_len=5,
        min_seq_len=2,
        n_folds=2,
        multi_skill_separator="_",
    )


class TestVocab:
    def test_indices_start_at_one_so_zero_stays_free_for_padding(self) -> None:
        vocab = Vocab("concept").fit(pd.Series(["b", "a", "a", None], dtype="string"))
        assert vocab.mapping == {"a": 1, "b": 2}
        assert PAD_INDEX not in vocab.mapping.values()
        assert vocab.size == 3  # two concepts plus the padding slot

    def test_unknown_values_map_to_na(self) -> None:
        vocab = Vocab("concept").fit(pd.Series(["a"], dtype="string"))
        assert vocab.transform(pd.Series(["z"], dtype="string")).isna().all()


class TestClean:
    def test_drops_rows_without_a_concept(self, config: PreprocessConfig) -> None:
        frame = make_frame(
            [("s1", "q1", "c1", 1, 1), ("s1", "q2", None, 0, 2), ("s1", "q3", "c2", 1, 3)]
        )
        assert len(clean(frame, config)) == 2

    def test_drops_responses_that_are_not_zero_or_one(self, config: PreprocessConfig) -> None:
        frame = make_frame([("s1", "q1", "c1", 1, 1), ("s1", "q2", "c2", 5, 2)])
        assert len(clean(frame, config)) == 1

    def test_expands_multi_skill_rows_into_one_row_per_skill(
        self, config: PreprocessConfig
    ) -> None:
        frame = make_frame([("s1", "q1", "1_13", 1, 1)])
        cleaned = clean(frame, config)
        assert sorted(cleaned["concept_id"]) == ["1", "13"]

    def test_keeps_composite_concept_when_expansion_is_disabled(self) -> None:
        config = PreprocessConfig(
            dataset="synthetic", expand_multi_skill=False, multi_skill_separator="_"
        )
        cleaned = clean(make_frame([("s1", "q1", "1_13", 1, 1)]), config)
        assert cleaned["concept_id"].tolist() == ["1_13"]

    def test_no_separator_leaves_underscored_concept_names_intact(self) -> None:
        """Junyi concepts are exercise names; splitting them would invent concepts."""
        config = PreprocessConfig(dataset="synthetic")
        assert config.multi_skill_separator is None
        cleaned = clean(make_frame([("s1", "q1", "telling_time_0.5", 1, 1)]), config)
        assert cleaned["concept_id"].tolist() == ["telling_time_0.5"]

    def test_sorts_by_learner_then_order(self, config: PreprocessConfig) -> None:
        frame = make_frame(
            [("s2", "q1", "c1", 1, 9), ("s1", "q2", "c1", 0, 5), ("s1", "q3", "c2", 1, 1)]
        )
        cleaned = clean(frame, config)
        assert cleaned["learner_id"].tolist() == ["s1", "s1", "s2"]
        assert cleaned["order"].tolist() == [1, 5, 9]


class TestSubsample:
    @pytest.fixture
    def frame(self) -> pd.DataFrame:
        return make_frame(
            [
                (f"s{learner}", f"q{step}", "c1", 1, step)
                for learner in range(10)
                for step in range(4)
            ]
        )

    def test_no_limit_returns_the_frame_untouched(self, frame, config) -> None:
        assert subsample(frame, config) is frame

    def test_keeps_the_requested_number_of_learners(self, frame, config) -> None:
        config.subsample_learners = 4
        assert subsample(frame, config)["learner_id"].nunique() == 4

    def test_keeps_every_interaction_of_a_sampled_learner(self, frame, config) -> None:
        """Sampling interactions instead would silently shorten every sequence."""
        config.subsample_learners = 4
        sampled = subsample(frame, config)
        assert sampled.groupby("learner_id").size().eq(4).all()

    def test_is_reproducible_for_a_fixed_seed(self, frame, config) -> None:
        config.subsample_learners = 4
        first = set(subsample(frame, config)["learner_id"])
        assert first == set(subsample(frame, config)["learner_id"])

    def test_asking_for_more_learners_than_exist_keeps_all(self, frame, config) -> None:
        config.subsample_learners = 999
        assert len(subsample(frame, config)) == len(frame)


class TestBuildSequences:
    def test_pads_to_max_seq_len_and_marks_real_steps(self, config: PreprocessConfig) -> None:
        frame = clean(
            make_frame([("s1", f"q{i}", f"c{i % 2}", i % 2, i) for i in range(3)]), config
        )
        bundle = build_sequences(frame, config)
        assert bundle.concepts.shape == (1, config.max_seq_len)
        assert bundle.mask[0].tolist() == [True, True, True, False, False]
        assert (bundle.concepts[0][3:] == PAD_INDEX).all()
        assert (bundle.responses[0][3:] == -1).all()

    def test_drops_learners_below_min_seq_len(self, config: PreprocessConfig) -> None:
        frame = clean(
            make_frame(
                [("short", "q1", "c1", 1, 1)] + [("long", f"q{i}", "c1", 1, i) for i in range(4)]
            ),
            config,
        )
        bundle = build_sequences(frame, config)
        assert bundle.learner_ids.tolist() == ["long"]

    def test_chunks_a_long_learner_into_several_windows(self, config: PreprocessConfig) -> None:
        frame = clean(make_frame([("s1", f"q{i}", "c1", 1, i) for i in range(12)]), config)
        bundle = build_sequences(frame, config)
        # 12 interactions / width 5 -> windows of 5, 5, 2
        assert bundle.n_sequences == 3
        assert bundle.lengths().tolist() == [5, 5, 2]
        assert bundle.n_interactions == 12
        # every window still belongs to the same learner
        assert set(bundle.learner_index.tolist()) == {0}

    def test_truncates_instead_of_chunking_when_disabled(self) -> None:
        config = PreprocessConfig(
            dataset="synthetic", max_seq_len=5, min_seq_len=2, chunk_long_sequences=False
        )
        frame = clean(make_frame([("s1", f"q{i}", "c1", 1, i) for i in range(12)]), config)
        bundle = build_sequences(frame, config)
        assert bundle.n_sequences == 1
        assert bundle.n_interactions == 5

    def test_raises_when_nothing_survives(self, config: PreprocessConfig) -> None:
        frame = clean(make_frame([("s1", "q1", "c1", 1, 1)]), config)
        with pytest.raises(ValueError, match="min_seq_len"):
            build_sequences(frame, config)


class TestSplitByLearner:
    @pytest.fixture
    def bundle(self, config: PreprocessConfig):
        rows = [
            (f"s{learner}", f"q{step}", "c1", step % 2, step)
            for learner in range(20)
            for step in range(6)
        ]
        return build_sequences(clean(make_frame(rows), config), config)

    def test_no_learner_appears_in_two_splits(self, bundle, config) -> None:
        splits = split_by_learner(bundle, config)
        test = set(splits["test"]["learner_slots"])
        for fold in splits["folds"]:
            train = set(fold["train_learner_slots"])
            valid = set(fold["valid_learner_slots"])
            assert not train & valid
            assert not train & test
            assert not valid & test

    def test_every_learner_is_used_exactly_once_per_fold(self, bundle, config) -> None:
        splits = split_by_learner(bundle, config)
        test = set(splits["test"]["learner_slots"])
        n_learners = len(bundle.learner_ids)
        for fold in splits["folds"]:
            covered = set(fold["train_learner_slots"]) | set(fold["valid_learner_slots"]) | test
            assert len(covered) == n_learners

    def test_sequence_rows_belong_to_their_split_learners(self, bundle, config) -> None:
        """A chunked learner must not have one window in train and another in valid."""
        splits = split_by_learner(bundle, config)
        for fold in splits["folds"]:
            valid_owners = set(bundle.learner_index[fold["valid_sequence_rows"]].tolist())
            assert valid_owners <= set(fold["valid_learner_slots"])
            train_owners = set(bundle.learner_index[fold["train_sequence_rows"]].tolist())
            assert train_owners <= set(fold["train_learner_slots"])

    def test_split_is_reproducible_for_a_fixed_seed(self, bundle, config) -> None:
        first = split_by_learner(bundle, config)
        second = split_by_learner(bundle, config)
        assert first["test"]["learner_slots"] == second["test"]["learner_slots"]

    def test_different_seed_gives_a_different_split(self, bundle, config) -> None:
        other = PreprocessConfig(**{**config.__dict__, "seed": config.seed + 1})
        assert (
            split_by_learner(bundle, config)["test"]["learner_slots"]
            != split_by_learner(bundle, other)["test"]["learner_slots"]
        )

    def test_test_share_matches_the_requested_ratio(self, bundle, config) -> None:
        splits = split_by_learner(bundle, config)
        expected = round(len(bundle.learner_ids) * config.test_ratio)
        assert len(splits["test"]["learner_slots"]) == expected

    def test_padding_is_never_a_real_interaction(self, bundle) -> None:
        assert bool((bundle.responses[~bundle.mask] == -1).all())
        assert bool((bundle.concepts[~bundle.mask] == PAD_INDEX).all())
        assert np.array_equal(bundle.lengths(), bundle.mask.sum(axis=1))
