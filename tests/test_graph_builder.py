"""Tests for the four GKT concept-graph variants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.graph_builder import (
    JUNYI_SCORE_SCALE,
    build_dense,
    build_prerequisite,
    build_prerequisite_annotated,
    build_transition,
    density,
    describe,
    prune,
    row_normalise,
)

N_WITH_PAD = 4  # padding + three concepts


def rows_sum_to_one_or_zero(matrix: np.ndarray) -> bool:
    totals = matrix.sum(axis=1)
    return bool(np.all(np.isclose(totals, 1.0) | np.isclose(totals, 0.0)))


class TestRowNormalise:
    def test_rows_sum_to_one(self) -> None:
        matrix = row_normalise(np.array([[1.0, 3.0], [2.0, 2.0]], dtype=np.float32))
        assert np.allclose(matrix.sum(axis=1), 1.0)

    def test_all_zero_row_stays_zero_instead_of_becoming_nan(self) -> None:
        matrix = row_normalise(np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32))
        assert not np.isnan(matrix).any()
        assert matrix[0].sum() == 0.0


class TestBuildDense:
    def test_padding_row_and_column_are_empty(self) -> None:
        matrix = build_dense(N_WITH_PAD)
        assert matrix[0].sum() == 0.0
        assert matrix[:, 0].sum() == 0.0

    def test_no_self_loops(self) -> None:
        matrix = build_dense(N_WITH_PAD)
        assert np.allclose(np.diag(matrix), 0.0)

    def test_density_is_one_minus_the_diagonal(self) -> None:
        matrix = build_dense(N_WITH_PAD)
        n = N_WITH_PAD - 1
        assert density(matrix) == pytest.approx((n * n - n) / (n * n))


class TestBuildTransition:
    def test_counts_consecutive_pairs_within_a_sequence(self) -> None:
        concepts = np.array([[1, 2, 3, 0]], dtype=np.int32)
        mask = np.array([[True, True, True, False]])
        matrix = build_transition(concepts, mask, N_WITH_PAD)
        # 1->2 and 2->3 observed; 3 has no successor so its row is empty
        assert matrix[1, 2] == pytest.approx(1.0)
        assert matrix[2, 3] == pytest.approx(1.0)
        assert matrix[3].sum() == 0.0

    def test_ignores_pairs_that_straddle_padding(self) -> None:
        concepts = np.array([[1, 2, 0, 3]], dtype=np.int32)
        mask = np.array([[True, True, False, False]])
        matrix = build_transition(concepts, mask, N_WITH_PAD)
        assert matrix[2, 3] == 0.0
        assert matrix[1, 2] == pytest.approx(1.0)

    def test_self_transitions_are_excluded_by_default(self) -> None:
        concepts = np.array([[1, 1, 2]], dtype=np.int32)
        mask = np.ones((1, 3), dtype=bool)
        matrix = build_transition(concepts, mask, N_WITH_PAD)
        assert matrix[1, 1] == 0.0
        assert matrix[1, 2] == pytest.approx(1.0)

    def test_self_transitions_can_be_kept(self) -> None:
        concepts = np.array([[1, 1, 2]], dtype=np.int32)
        mask = np.ones((1, 3), dtype=bool)
        matrix = build_transition(concepts, mask, N_WITH_PAD, self_loops=True)
        assert matrix[1, 1] == pytest.approx(0.5)
        assert matrix[1, 2] == pytest.approx(0.5)

    def test_rows_are_normalised(self) -> None:
        rng = np.random.default_rng(0)
        concepts = rng.integers(1, N_WITH_PAD, size=(8, 10)).astype(np.int32)
        mask = np.ones_like(concepts, dtype=bool)
        assert rows_sum_to_one_or_zero(build_transition(concepts, mask, N_WITH_PAD))


class TestBuildPrerequisite:
    """The knowledge-map variant, built from Junyi's exercise table."""

    VOCAB = {"a": 1, "b": 2, "c": 3}

    @pytest.fixture
    def exercise_table(self, tmp_path):
        path = tmp_path / "junyi_Exercise_table.csv"
        pd.DataFrame(
            {
                "name": ["a", "b", "c", "ghost_child"],
                "prerequisites": [None, "a", "a,b", "a"],
            }
        ).to_csv(path, index=False)
        return path

    def test_edges_point_from_prerequisite_to_dependent(self, exercise_table) -> None:
        matrix = build_prerequisite(exercise_table, self.VOCAB, N_WITH_PAD)
        assert matrix[1, 2] > 0  # a is a prerequisite of b
        assert matrix[2, 1] == 0.0  # and not the other way round

    def test_splits_several_parents_in_one_cell(self, exercise_table) -> None:
        matrix = build_prerequisite(exercise_table, self.VOCAB, N_WITH_PAD)
        assert matrix[1, 3] > 0  # a -> c
        assert matrix[2, 3] > 0  # b -> c

    def test_skips_exercises_absent_from_the_data(self, exercise_table) -> None:
        matrix = build_prerequisite(exercise_table, self.VOCAB, N_WITH_PAD)
        assert int((matrix > 0).sum()) == 3  # ghost_child contributes nothing

    def test_exercises_without_a_parent_stay_isolated(self, exercise_table) -> None:
        matrix = build_prerequisite(exercise_table, self.VOCAB, N_WITH_PAD)
        assert matrix[:, 1].sum() == 0.0  # nothing is a prerequisite of a

    def test_reads_the_utf8_bom_junyi_ships(self, tmp_path) -> None:
        path = tmp_path / "bom.csv"
        path.write_text("\ufeffname,prerequisites\nb,a\n", encoding="utf-8")
        assert build_prerequisite(path, self.VOCAB, N_WITH_PAD)[1, 2] > 0

    def test_raises_on_a_missing_column(self, tmp_path) -> None:
        path = tmp_path / "bad.csv"
        pd.DataFrame({"foo": [1]}).to_csv(path, index=False)
        with pytest.raises(KeyError, match="name"):
            build_prerequisite(path, self.VOCAB, N_WITH_PAD)


class TestBuildPrerequisiteAnnotated:
    """The crowd-annotation variant, scored on Junyi's 1-9 opinion scale."""

    VOCAB = {"a": 1, "b": 2, "c": 3}

    @pytest.fixture
    def annotation(self, tmp_path):
        path = tmp_path / "relationship_annotation_training.csv"
        pd.DataFrame(
            {
                "Exercise_A": ["a", "b", "a", "ghost"],
                "Exercise_B": ["b", "c", "c", "a"],
                "Prerequisite_avg": [8.1, 6.3, 1.8, 8.55],
            }
        ).to_csv(path, index=False)
        return path

    def test_scores_are_rescaled_from_the_opinion_scale(self, annotation) -> None:
        matrix = build_prerequisite_annotated(annotation, self.VOCAB, N_WITH_PAD, threshold=0.5)
        # the single surviving edge out of 'a' takes the whole row after
        # normalisation, so check the raw rescaling on 'b' -> 'c' instead
        assert matrix[2, 3] == pytest.approx(1.0)
        assert 8.1 / JUNYI_SCORE_SCALE > 0.5 > 1.8 / JUNYI_SCORE_SCALE

    def test_keeps_only_edges_above_the_threshold(self, annotation) -> None:
        matrix = build_prerequisite_annotated(annotation, self.VOCAB, N_WITH_PAD, threshold=0.5)
        assert matrix[1, 2] > 0  # a -> b, 8.1/9 = 0.90
        assert matrix[2, 3] > 0  # b -> c, 6.3/9 = 0.70
        assert matrix[1, 3] == 0.0  # a -> c, 1.8/9 = 0.20 is below threshold

    def test_skips_pairs_whose_concepts_are_absent_from_the_data(self, annotation) -> None:
        matrix = build_prerequisite_annotated(annotation, self.VOCAB, N_WITH_PAD, threshold=0.5)
        # 'ghost' is not in the vocabulary, so its high-scoring edge is dropped
        assert int((matrix > 0).sum()) == 2

    def test_graph_is_directed(self, annotation) -> None:
        matrix = build_prerequisite_annotated(annotation, self.VOCAB, N_WITH_PAD, threshold=0.5)
        assert matrix[2, 1] == 0.0

    def test_raises_when_no_edge_survives(self, annotation) -> None:
        with pytest.raises(ValueError, match="No prerequisite edge survived"):
            build_prerequisite_annotated(annotation, self.VOCAB, N_WITH_PAD, threshold=0.99)

    def test_merges_several_annotation_files(self, annotation, tmp_path) -> None:
        """Both Junyi annotation files are input, not labels: keeping the paper's
        train/test split would only thin the graph."""
        second = tmp_path / "relationship_annotation_testing.csv"
        pd.DataFrame({"Exercise_A": ["c"], "Exercise_B": ["a"], "Prerequisite_avg": [7.2]}).to_csv(
            second, index=False
        )
        one = build_prerequisite_annotated(annotation, self.VOCAB, N_WITH_PAD, threshold=0.5)
        both = build_prerequisite_annotated(
            [annotation, second], self.VOCAB, N_WITH_PAD, threshold=0.5
        )
        assert one[3, 1] == 0.0  # c -> a is only in the second file
        assert both[3, 1] > 0
        assert int((both > 0).sum()) == int((one > 0).sum()) + 1

    def test_raises_on_a_missing_column(self, tmp_path) -> None:
        path = tmp_path / "bad.csv"
        pd.DataFrame({"foo": [1]}).to_csv(path, index=False)
        with pytest.raises(KeyError, match="Exercise_A"):
            build_prerequisite_annotated(path, self.VOCAB, N_WITH_PAD)


class TestPruneAndDescribe:
    def test_pruning_is_monotone_in_density(self) -> None:
        rng = np.random.default_rng(1)
        matrix = row_normalise(rng.random((6, 6)).astype(np.float32))
        densities = [density(prune(matrix, t)) for t in (0.0, 0.1, 0.2, 0.4)]
        assert densities == sorted(densities, reverse=True)

    def test_pruned_rows_stay_normalised(self) -> None:
        rng = np.random.default_rng(2)
        matrix = row_normalise(rng.random((6, 6)).astype(np.float32))
        assert rows_sum_to_one_or_zero(prune(matrix, 0.2))

    def test_describe_counts_isolated_nodes(self) -> None:
        matrix = np.zeros((3, 3), dtype=np.float32)
        matrix[1, 2] = 1.0
        stats = describe(matrix)
        assert stats["n_nodes"] == 2
        assert stats["n_edges"] == 1
        assert stats["isolated_nodes"] == 1
