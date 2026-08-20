"""Tests for masked metrics and the masked loss.

Padding is up to 90% of a batch, and the majority-class baseline ranges from
0.63 to 0.83 across the four benchmarks, so these two facts -- masking and the
baseline -- decide whether a reported number means anything.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.evaluation.metrics import accuracy_by_position, compute_metrics, flatten
from src.training.loss import masked_bce, shift_for_next_step


class TestFlatten:
    def test_keeps_only_valid_steps(self) -> None:
        pred = torch.tensor([[0.9, 0.1, 0.5]])
        true = torch.tensor([[1, 0, 1]])
        mask = torch.tensor([[True, True, False]])
        y_pred, y_true = flatten(pred, true, mask)
        assert y_pred.tolist() == pytest.approx([0.9, 0.1])
        assert y_true.tolist() == [1, 0]

    def test_rejects_mismatched_shapes(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            flatten(torch.zeros(1, 3), torch.zeros(1, 4), torch.ones(1, 3, dtype=torch.bool))

    def test_accepts_numpy_as_well_as_torch(self) -> None:
        y_pred, _ = flatten(np.array([[0.7]]), np.array([[1]]), np.array([[True]]))
        assert y_pred.tolist() == pytest.approx([0.7])


class TestComputeMetrics:
    def test_padding_never_reaches_the_score(self) -> None:
        """Garbage under the mask must not move any metric."""
        pred = torch.tensor([[0.9, 0.2, 0.0]])
        true = torch.tensor([[1, 0, 1]])
        mask = torch.tensor([[True, True, False]])
        clean = compute_metrics(pred, true, mask)

        noisy = pred.clone()
        noisy[0, 2] = 0.99
        assert compute_metrics(noisy, true, mask).to_dict() == clean.to_dict()

    def test_perfect_separation_scores_auc_one(self) -> None:
        pred = torch.tensor([[0.9, 0.8, 0.2, 0.1]])
        true = torch.tensor([[1, 1, 0, 0]])
        mask = torch.ones(1, 4, dtype=torch.bool)
        assert compute_metrics(pred, true, mask).auc == pytest.approx(1.0)

    def test_majority_baseline_is_the_larger_class_share(self) -> None:
        """On Junyi this is 0.8288 -- the ACC of learning nothing."""
        true = torch.tensor([[1, 1, 1, 0]])
        metrics = compute_metrics(torch.full((1, 4), 0.5), true, torch.ones(1, 4, dtype=torch.bool))
        assert metrics.positive_rate == pytest.approx(0.75)
        assert metrics.majority_baseline == pytest.approx(0.75)

    def test_baseline_flips_when_the_majority_is_incorrect(self) -> None:
        """assist2017 has a 0.3727 correct rate; its baseline predicts 'wrong'."""
        true = torch.tensor([[0, 0, 0, 1]])
        metrics = compute_metrics(torch.full((1, 4), 0.5), true, torch.ones(1, 4, dtype=torch.bool))
        assert metrics.positive_rate == pytest.approx(0.25)
        assert metrics.majority_baseline == pytest.approx(0.75)

    def test_lift_is_negative_when_worse_than_guessing(self) -> None:
        true = torch.tensor([[1, 1, 1, 0]])
        pred = torch.tensor([[0.1, 0.1, 0.1, 0.9]])
        metrics = compute_metrics(pred, true, torch.ones(1, 4, dtype=torch.bool))
        assert metrics.acc == pytest.approx(0.0)
        assert metrics.lift_over_baseline < 0

    def test_single_class_gives_nan_auc_rather_than_raising(self) -> None:
        """Tiny validation folds and smoke tests hit this; a crash would be worse."""
        metrics = compute_metrics(
            torch.tensor([[0.6, 0.7]]), torch.tensor([[1, 1]]), torch.ones(1, 2, dtype=torch.bool)
        )
        assert np.isnan(metrics.auc)
        assert metrics.acc == pytest.approx(1.0)

    def test_empty_mask_returns_nan_and_zero_count(self) -> None:
        metrics = compute_metrics(
            torch.rand(2, 5),
            torch.zeros(2, 5, dtype=torch.long),
            torch.zeros(2, 5, dtype=torch.bool),
        )
        assert metrics.n_interactions == 0
        assert np.isnan(metrics.auc)

    def test_rmse_matches_the_manual_computation(self) -> None:
        pred = torch.tensor([[0.5, 0.0]])
        true = torch.tensor([[1, 0]])
        metrics = compute_metrics(pred, true, torch.ones(1, 2, dtype=torch.bool))
        assert metrics.rmse == pytest.approx(np.sqrt((0.25 + 0.0) / 2))


class TestAccuracyByPosition:
    def test_bands_partition_the_sequence(self) -> None:
        """RQ1 needs metrics sliced by position, not pooled over the sequence."""
        pred = torch.cat([torch.full((1, 20), 0.9), torch.full((1, 20), 0.1)], dim=1)
        true = torch.ones(1, 40, dtype=torch.long)
        mask = torch.ones(1, 40, dtype=torch.bool)
        bands = accuracy_by_position(pred, true, mask, bands=(("early", 0, 20), ("mid", 20, 40)))
        assert bands["early"].acc == pytest.approx(1.0)
        assert bands["mid"].acc == pytest.approx(0.0)
        assert bands["early"].n_interactions == bands["mid"].n_interactions == 20

    def test_bands_beyond_the_sequence_are_dropped(self) -> None:
        bands = accuracy_by_position(
            torch.rand(1, 10),
            torch.ones(1, 10, dtype=torch.long),
            torch.ones(1, 10, dtype=torch.bool),
            bands=(("early", 0, 5), ("late", 100, 200)),
        )
        assert set(bands) == {"early"}


class TestMaskedBce:
    def test_padding_contributes_nothing(self) -> None:
        pred = torch.tensor([[0.9, 0.5]])
        true = torch.tensor([[1, 0]])
        both = torch.tensor([[True, True]])
        first_only = torch.tensor([[True, False]])
        assert masked_bce(pred, true, first_only) < masked_bce(pred, true, both)

    def test_garbage_under_the_mask_does_not_change_the_loss(self) -> None:
        mask = torch.tensor([[True, False]])
        true = torch.tensor([[1, 0]])
        a = masked_bce(torch.tensor([[0.9, 0.01]]), true, mask)
        b = masked_bce(torch.tensor([[0.9, 0.99]]), true, mask)
        assert a.item() == pytest.approx(b.item())

    def test_normalises_by_valid_steps_not_tensor_size(self) -> None:
        """Otherwise a batch of short sequences would produce a smaller gradient."""
        pred = torch.full((1, 100), 0.5)
        true = torch.ones(1, 100, dtype=torch.long)
        short = torch.zeros(1, 100, dtype=torch.bool)
        short[0, :5] = True
        full = torch.ones(1, 100, dtype=torch.bool)
        assert masked_bce(pred, true, short).item() == pytest.approx(
            masked_bce(pred, true, full).item()
        )

    def test_all_padding_batch_gives_zero_not_nan(self) -> None:
        """A NaN here would poison the optimiser state for the rest of the run."""
        loss = masked_bce(
            torch.full((2, 4), 0.5),
            torch.ones(2, 4, dtype=torch.long),
            torch.zeros(2, 4, dtype=torch.bool),
        )
        assert torch.isfinite(loss) and loss.item() == pytest.approx(0.0)

    def test_saturated_predictions_stay_finite(self) -> None:
        loss = masked_bce(
            torch.tensor([[0.0]]), torch.tensor([[1]]), torch.ones(1, 1, dtype=torch.bool)
        )
        assert torch.isfinite(loss)

    def test_logit_form_matches_the_probability_form(self) -> None:
        logits = torch.tensor([[1.5, -0.7]])
        true = torch.tensor([[1, 0]])
        mask = torch.ones(1, 2, dtype=torch.bool)
        assert masked_bce(logits, true, mask, from_logits=True).item() == pytest.approx(
            masked_bce(torch.sigmoid(logits), true, mask).item(), abs=1e-6
        )

    def test_reduction_none_keeps_the_shape_and_zeroes_padding(self) -> None:
        per_step = masked_bce(
            torch.full((2, 3), 0.5),
            torch.ones(2, 3, dtype=torch.long),
            torch.tensor([[True, False, True], [False, False, True]]),
            reduction="none",
        )
        assert per_step.shape == (2, 3)
        assert per_step[0, 1].item() == 0.0

    def test_rejects_mismatched_shapes(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            masked_bce(torch.zeros(1, 3), torch.zeros(1, 4), torch.ones(1, 3, dtype=torch.bool))

    def test_rejects_an_unknown_reduction(self) -> None:
        with pytest.raises(ValueError, match="reduction"):
            masked_bce(
                torch.zeros(1, 2),
                torch.zeros(1, 2),
                torch.ones(1, 2, dtype=torch.bool),
                reduction="avg",
            )


class TestShiftForNextStep:
    def test_output_t_is_compared_against_target_t_plus_one(self) -> None:
        pred = torch.tensor([[0.1, 0.2, 0.3]])
        true = torch.tensor([[1, 0, 1]])
        mask = torch.ones(1, 3, dtype=torch.bool)
        shifted_pred, shifted_true, shifted_mask = shift_for_next_step(pred, true, mask)
        assert shifted_pred.flatten().tolist() == pytest.approx([0.1, 0.2])
        assert shifted_true.tolist() == [[0, 1]]
        assert shifted_mask.tolist() == [[True, True]]

    def test_a_step_counts_only_when_both_it_and_its_successor_are_real(self) -> None:
        mask = torch.tensor([[True, True, False]])
        _, _, shifted = shift_for_next_step(torch.zeros(1, 3), torch.zeros(1, 3), mask)
        assert shifted.tolist() == [[True, False]]
