"""Tests for DKT (Piech et al., 2015).

The two tests that matter most are the readout index and causality. Both guard
failures that a loss curve cannot show: a model reading its prediction at the
wrong concept still trains happily, and a model that sees the next response
scores beautifully and is worthless.
"""

from __future__ import annotations

import pytest
import torch

from src.models.base import BaseKTModel
from src.models.dkt import DKT
from src.models.registry import build_model, get_model_class

N_CONCEPTS = 8  # 7 real concepts plus the padding slot


@pytest.fixture
def model() -> DKT:
    torch.manual_seed(0)
    return DKT(n_concepts=N_CONCEPTS, emb_size=16, hidden_size=16, dropout=0.0)


@pytest.fixture
def batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    concepts = torch.randint(1, N_CONCEPTS, (4, 10))
    responses = torch.randint(0, 2, (4, 10))
    mask = torch.ones(4, 10, dtype=torch.bool)
    return concepts, responses, mask


class TestRegistration:
    def test_dkt_is_reachable_by_name(self) -> None:
        """`model.name: dkt` in a YAML file must be enough to construct it."""
        assert get_model_class("dkt") is DKT

    def test_registry_builds_it_with_config_hyperparameters(self) -> None:
        model = build_model("dkt", n_concepts=N_CONCEPTS, emb_size=8, hidden_size=12)
        assert isinstance(model, DKT)
        assert model.hidden_size == 12

    def test_it_honours_the_shared_contract(self, model: DKT) -> None:
        assert isinstance(model, BaseKTModel)
        assert model.uses_questions is False


class TestForward:
    def test_returns_one_probability_per_step(self, model: DKT, batch) -> None:
        concepts, responses, mask = batch
        out = model(concepts, responses, None, mask)
        assert out.shape == concepts.shape
        assert out.dtype == torch.float32

    def test_outputs_are_probabilities(self, model: DKT, batch) -> None:
        out = model(*batch[:2], None, batch[2])
        assert torch.all((out >= 0) & (out <= 1))

    def test_accepts_and_ignores_question_ids(self, model: DKT, batch) -> None:
        """DKT is concept-level; the argument exists only for the shared signature."""
        concepts, responses, mask = batch
        questions = torch.randint(1, 50, concepts.shape)
        assert torch.equal(
            model(concepts, responses, None, mask), model(concepts, responses, questions, mask)
        )

    def test_padded_steps_do_not_crash_the_embedding(self, model: DKT) -> None:
        """Padding is concept 0 with response 0, which must map to embedding index 0."""
        concepts = torch.tensor([[3, 4, 0, 0]])
        responses = torch.tensor([[1, 0, 0, 0]])
        mask = torch.tensor([[True, True, False, False]])
        assert torch.isfinite(model(concepts, responses, None, mask)).all()

    def test_interaction_index_stays_inside_the_alphabet(self, model: DKT) -> None:
        concepts = torch.full((1, 3), N_CONCEPTS - 1)
        responses = torch.ones(1, 3, dtype=torch.long)
        assert (concepts + responses * N_CONCEPTS).max() < model.n_interactions


class TestReadoutIndex:
    """DKT emits a vector over every concept; position t must be read at concept[t+1].

    Reading it at concept[t] instead trains fine and scores the model on a
    question it was never asked -- the classic silent implementation slip.
    """

    def test_prediction_tracks_the_next_concept_not_the_current_one(self, model: DKT) -> None:
        model.eval()
        responses = torch.tensor([[1, 1, 1]])
        base = torch.tensor([[2, 3, 4]])
        changed_next = torch.tensor([[2, 5, 4]])  # differs at t=1, the *next* concept for t=0

        with torch.no_grad():
            before = model(base, responses)
            after = model(changed_next, responses)

        # Position 0 predicts step 1, so changing concept[1] must move it.
        assert not torch.isclose(before[0, 0], after[0, 0], atol=1e-6)

    def test_prediction_at_the_last_position_is_never_scored(self, model: DKT) -> None:
        """It has no next step; shift_for_next_step drops it, so it may be anything."""
        from src.training.loss import shift_for_next_step

        concepts = torch.tensor([[1, 2, 3]])
        responses = torch.tensor([[1, 0, 1]])
        mask = torch.ones(1, 3, dtype=torch.bool)
        predictions, targets, kept = shift_for_next_step(
            model(concepts, responses, None, mask), responses, mask
        )
        assert predictions.shape == targets.shape == kept.shape == (1, 2)


class TestCausality:
    def test_passes_the_shared_causality_check(self, model: DKT) -> None:
        model.assert_causal()

    def test_a_future_response_cannot_move_an_earlier_prediction(self, model: DKT) -> None:
        model.eval()
        concepts = torch.tensor([[1, 2, 3, 4, 5]])
        responses = torch.tensor([[1, 0, 1, 0, 1]])
        flipped = responses.clone()
        flipped[0, -1] = 0

        with torch.no_grad():
            before = model(concepts, responses)
            after = model(concepts, flipped)
        assert torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6)

    def test_a_past_response_does_move_later_predictions(self, model: DKT) -> None:
        """The mirror image: a model ignoring history would also pass the check above."""
        model.eval()
        concepts = torch.tensor([[1, 2, 3, 4, 5]])
        responses = torch.tensor([[1, 0, 1, 0, 1]])
        flipped = responses.clone()
        flipped[0, 0] = 0

        with torch.no_grad():
            before = model(concepts, responses)
            after = model(concepts, flipped)
        assert not torch.allclose(before[:, 1:], after[:, 1:], atol=1e-6)


class TestGradients:
    def test_every_parameter_receives_a_gradient(self, model: DKT, batch) -> None:
        from src.training.loss import masked_bce, shift_for_next_step

        concepts, responses, mask = batch
        predictions, targets, kept = shift_for_next_step(
            model(concepts, responses, None, mask), responses, mask
        )
        masked_bce(predictions, targets, kept).backward()

        missing = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and (parameter.grad is None or parameter.grad.abs().sum() == 0)
        ]
        assert missing == [], f"no gradient reached: {missing}"

    def test_gradients_are_finite(self, model: DKT, batch) -> None:
        from src.training.loss import masked_bce, shift_for_next_step

        concepts, responses, mask = batch
        predictions, targets, kept = shift_for_next_step(
            model(concepts, responses, None, mask), responses, mask
        )
        masked_bce(predictions, targets, kept).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    def test_the_padding_embedding_stays_zero(self, model: DKT) -> None:
        assert torch.count_nonzero(model.embedding.weight[0]) == 0


class TestVariants:
    @pytest.mark.parametrize("rnn_type", ["lstm", "gru", "rnn"])
    def test_every_recurrent_cell_runs(self, rnn_type: str, batch) -> None:
        model = DKT(n_concepts=N_CONCEPTS, emb_size=8, hidden_size=8, rnn_type=rnn_type)
        assert model(*batch[:2], None, batch[2]).shape == batch[0].shape

    def test_unknown_cell_is_reported(self) -> None:
        with pytest.raises(ValueError, match="rnn_type"):
            DKT(n_concepts=N_CONCEPTS, rnn_type="transformer")

    def test_one_hot_encoding_matches_the_original_paper(self, batch) -> None:
        """Piech et al. feed a 2C one-hot; the default learns an embedding instead."""
        model = DKT(n_concepts=N_CONCEPTS, hidden_size=8, use_one_hot=True)
        assert model.embedding is None
        assert model.rnn.input_size == 2 * N_CONCEPTS
        assert model(*batch[:2], None, batch[2]).shape == batch[0].shape

    def test_stacked_layers_run(self, batch) -> None:
        model = DKT(n_concepts=N_CONCEPTS, emb_size=8, hidden_size=8, num_layers=2, dropout=0.1)
        assert model(*batch[:2], None, batch[2]).shape == batch[0].shape


class TestLearning:
    def test_it_learns_a_trivially_predictable_sequence(self) -> None:
        """A model that cannot fit this has a wiring bug, not a tuning problem."""
        torch.manual_seed(0)
        # Concept 1 is always answered correctly, concept 2 always wrongly.
        concepts = torch.tensor([[1, 2, 1, 2, 1, 2, 1, 2]]).repeat(16, 1)
        responses = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0]]).repeat(16, 1)
        mask = torch.ones_like(concepts, dtype=torch.bool)

        from src.training.loss import masked_bce, shift_for_next_step

        model = DKT(n_concepts=3, emb_size=16, hidden_size=16, dropout=0.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-2)

        losses = []
        for _ in range(60):
            predictions, targets, kept = shift_for_next_step(
                model(concepts, responses, None, mask), responses, mask
            )
            loss = masked_bce(predictions, targets, kept)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < 0.1, f"did not fit a deterministic pattern: loss {losses[-1]:.3f}"
