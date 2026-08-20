"""Tests for AKT (Ghosh et al., 2020).

Three of these matter more than the rest, because each guards a failure a loss
curve cannot show:

* **Alignment.** AKT natively scores step ``t`` at position ``t``; this project
  scores ``t+1``. The shift lives on one line of ``forward`` and an off-by-one
  there trains happily while scoring the model on the wrong question.
* **Causality.** The knowledge retriever must attend strictly into the past. Let
  it see the current interaction and the AUC goes near 1.0 and means nothing.
* **The Rasch penalty.** It is computed per batch, from the difficulties that
  batch used, so it must actually reach the difficulty parameters and must
  vanish when the Rasch embedding is ablated.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.models.akt import AKT, MonotonicAttention, _causal_mask
from src.models.base import BaseKTModel
from src.models.registry import build_model, get_model_class
from src.training.loss import masked_bce, shift_for_next_step

N_CONCEPTS = 8  # 7 real concepts plus the padding slot
N_QUESTIONS = 40

SMALL = dict(d_model=32, d_ff=64, n_heads=4, final_fc_dim=32, dropout=0.0)
"""A width that keeps the tests fast; every structural property is size free."""


@pytest.fixture
def model() -> AKT:
    torch.manual_seed(0)
    return AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, **SMALL)


@pytest.fixture
def batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    concepts = torch.randint(1, N_CONCEPTS, (4, 10))
    responses = torch.randint(0, 2, (4, 10))
    questions = torch.randint(1, N_QUESTIONS, (4, 10))
    mask = torch.ones(4, 10, dtype=torch.bool)
    return concepts, responses, questions, mask


class TestRegistration:
    def test_akt_is_reachable_by_name(self) -> None:
        """`model.name: akt` in a YAML file must be enough to construct it."""
        assert get_model_class("akt") is AKT

    def test_registry_builds_it_with_config_hyperparameters(self) -> None:
        model = build_model("akt", n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, **SMALL)
        assert isinstance(model, AKT)
        assert model.d_model == 32

    def test_it_honours_the_shared_contract(self, model: AKT) -> None:
        assert isinstance(model, BaseKTModel)
        assert model.uses_questions is True
        assert model.needs_graph is False


class TestForward:
    def test_returns_one_probability_per_step(self, model: AKT, batch) -> None:
        concepts, responses, questions, mask = batch
        out = model(concepts, responses, questions, mask)
        assert out.shape == concepts.shape
        assert out.dtype == torch.float32

    def test_outputs_are_probabilities(self, model: AKT, batch) -> None:
        out = model(*batch)
        assert torch.all((out >= 0) & (out <= 1))

    def test_outputs_are_finite_with_padding(self, model: AKT) -> None:
        """Padding is right-aligned and the masks are causal, so it cannot leak in."""
        concepts = torch.tensor([[3, 4, 0, 0]])
        responses = torch.tensor([[1, 0, 0, 0]])
        questions = torch.tensor([[7, 9, 0, 0]])
        mask = torch.tensor([[True, True, False, False]])
        assert torch.isfinite(model(concepts, responses, questions, mask)).all()

    def test_a_single_step_sequence_does_not_break_the_masks(self, model: AKT) -> None:
        """Length 1 leaves the retriever with an entirely masked row."""
        one = torch.ones(1, 1, dtype=torch.long)
        assert torch.isfinite(model(one, one, one, one.bool())).all()


class TestAlignment:
    """Position t must score step t+1, not step t."""

    def test_prediction_tracks_the_next_question_not_the_current_one(self, model: AKT) -> None:
        model.eval()
        concepts = torch.tensor([[2, 3, 4]])
        responses = torch.tensor([[1, 1, 1]])
        base = torch.tensor([[5, 6, 7]])
        changed_next = torch.tensor([[5, 11, 7]])  # differs at t=1, the *next* question for t=0

        with torch.no_grad():
            before = model(concepts, responses, base)
            after = model(concepts, responses, changed_next)
        assert not torch.isclose(before[0, 0], after[0, 0], atol=1e-6)

    def test_prediction_cannot_see_two_questions_ahead(self, model: AKT) -> None:
        """The mirror image: position t sees question[t+1], never question[t+2].

        Both directions are needed. A model reading question[t] would fail the
        test above; a model reading the whole question sequence at once would
        pass it and fail this one.
        """
        model.eval()
        concepts = torch.tensor([[2, 3, 4, 5]])
        responses = torch.tensor([[1, 1, 1, 1]])
        base = torch.tensor([[5, 6, 7, 8]])
        changed_later = torch.tensor([[5, 6, 7, 13]])  # differs at t=3 only

        with torch.no_grad():
            before = model(concepts, responses, base)
            after = model(concepts, responses, changed_later)
        # Positions 0 and 1 score steps 1 and 2, neither of which may consult
        # question[3].
        assert torch.allclose(before[:, :2], after[:, :2], atol=1e-6)

    def test_the_last_position_is_never_scored(self, model: AKT, batch) -> None:
        concepts, responses, questions, mask = batch
        predictions, targets, kept = shift_for_next_step(
            model(concepts, responses, questions, mask), responses, mask
        )
        assert predictions.shape == targets.shape == kept.shape == (4, 9)


class TestCausality:
    def test_passes_the_shared_causality_check(self, model: AKT) -> None:
        model.assert_causal()

    def test_a_future_response_cannot_move_an_earlier_prediction(self, model: AKT) -> None:
        model.eval()
        concepts = torch.tensor([[1, 2, 3, 4, 5]])
        responses = torch.tensor([[1, 0, 1, 0, 1]])
        questions = torch.tensor([[6, 7, 8, 9, 10]])
        flipped = responses.clone()
        flipped[0, -1] = 0

        with torch.no_grad():
            before = model(concepts, responses, questions)
            after = model(concepts, flipped, questions)
        assert torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6)

    def test_a_past_response_does_move_later_predictions(self, model: AKT) -> None:
        """A model ignoring history would also pass the check above."""
        model.eval()
        concepts = torch.tensor([[1, 2, 3, 4, 5]])
        responses = torch.tensor([[1, 0, 1, 0, 1]])
        questions = torch.tensor([[6, 7, 8, 9, 10]])
        flipped = responses.clone()
        flipped[0, 0] = 0

        with torch.no_grad():
            before = model(concepts, responses, questions)
            after = model(concepts, flipped, questions)
        assert not torch.allclose(before[:, 1:], after[:, 1:], atol=1e-6)


class TestMasks:
    def test_the_encoder_mask_includes_the_current_position(self) -> None:
        mask = _causal_mask(4, include_current=True, device=torch.device("cpu"))
        assert mask.shape == (1, 1, 4, 4)
        assert bool(mask[0, 0, 2, 2]) is True
        assert bool(mask[0, 0, 2, 3]) is False

    def test_the_retriever_mask_excludes_the_current_position(self) -> None:
        mask = _causal_mask(4, include_current=False, device=torch.device("cpu"))
        assert bool(mask[0, 0, 2, 2]) is False
        assert bool(mask[0, 0, 2, 1]) is True
        assert not mask[0, 0, 0].any(), "position 0 must have no permitted key"

    def test_the_retriever_zeroes_its_first_position(self) -> None:
        """Otherwise a fully masked softmax row averages the whole future."""
        torch.manual_seed(0)
        attention = MonotonicAttention(16, 4, dropout=0.0)
        x = torch.randn(2, 5, 16)
        mask = _causal_mask(5, include_current=False, device=x.device)
        with torch.no_grad():
            out = attention(x, x, x, mask, zero_first=True)
        # zero_first zeroes the attended values; the output projection's bias is
        # all that survives, so every sequence in the batch agrees there.
        assert torch.allclose(out[0, 0], out[1, 0], atol=1e-6)


class TestRasch:
    def test_question_difficulty_changes_the_prediction(self, model: AKT) -> None:
        """Two questions of the same concept must not be interchangeable."""
        model.eval()
        concepts = torch.tensor([[3, 3, 3]])
        responses = torch.tensor([[1, 1, 1]])
        with torch.no_grad():
            model.difficulty.weight[5] = 2.0
            model.difficulty.weight[6] = -2.0
            easy = model(concepts, responses, torch.tensor([[1, 5, 1]]))
            hard = model(concepts, responses, torch.tensor([[1, 6, 1]]))
        assert not torch.isclose(easy[0, 0], hard[0, 0], atol=1e-6)

    def test_the_penalty_is_positive_and_scales_with_the_coefficient(self, batch) -> None:
        concepts, responses, questions, mask = batch
        torch.manual_seed(0)
        weak = AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, l2_reg=1e-5, **SMALL)
        torch.manual_seed(0)
        strong = AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, l2_reg=1e-3, **SMALL)

        weak(concepts, responses, questions, mask)
        strong(concepts, responses, questions, mask)
        weak_penalty = weak.regularisation().item()
        assert weak_penalty > 0
        assert strong.regularisation().item() == pytest.approx(100 * weak_penalty, rel=1e-4)

    def test_the_penalty_reaches_the_difficulty_parameters(self, model: AKT, batch) -> None:
        """It is the only gradient path that can shrink an unused difficulty."""
        model(*batch)
        model.regularisation().backward()
        assert model.difficulty.weight.grad is not None
        assert model.difficulty.weight.grad.abs().sum() > 0

    def test_the_penalty_is_zero_without_rasch(self, batch) -> None:
        concepts, responses, questions, mask = batch
        model = AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, use_rasch=False, **SMALL)
        model(concepts, responses, questions, mask)
        assert model.regularisation().item() == 0.0

    def test_the_penalty_is_zero_before_any_forward_pass(self, model: AKT) -> None:
        assert model.regularisation().item() == 0.0

    def test_rasch_without_a_question_vocabulary_is_refused(self) -> None:
        with pytest.raises(ValueError, match="use_rasch"):
            AKT(n_concepts=N_CONCEPTS, n_questions=None, **SMALL)

    def test_the_concept_ablation_ignores_question_ids(self, batch) -> None:
        concepts, responses, questions, mask = batch
        model = AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, use_rasch=False, **SMALL)
        model.eval()
        with torch.no_grad():
            with_ids = model(concepts, responses, questions, mask)
            without = model(concepts, responses, None, mask)
        assert torch.allclose(with_ids, without, atol=1e-6)


class TestAblations:
    @pytest.mark.parametrize(
        ("monotonic", "context_aware"),
        [(True, True), (True, False), (False, True), (False, False)],
    )
    def test_every_rq3_variant_runs(self, monotonic: bool, context_aware: bool, batch) -> None:
        model = AKT(
            n_concepts=N_CONCEPTS,
            n_questions=N_QUESTIONS,
            monotonic_attention=monotonic,
            distance_decay=context_aware,
            **SMALL,
        )
        assert model(*batch).shape == batch[0].shape

    def test_ablating_the_decay_removes_its_parameter(self, batch) -> None:
        model = AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, **SMALL)
        plain = AKT(
            n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, monotonic_attention=False, **SMALL
        )
        assert any(name.endswith("decay") for name, _ in model.named_parameters())
        assert not any(name.endswith("decay") for name, _ in plain.named_parameters())

    def test_the_decay_rate_can_never_go_negative(self) -> None:
        """A negative theta would make attention *grow* with distance.

        Softplus rules that out by construction rather than by hoping the
        optimiser stays in range. At a plausible raw value the rate is strictly
        positive; pushed absurdly low it underflows to exactly zero, which is
        the no-decay case -- it never inverts, which is the guarantee that
        matters (docs/PLAN.md, task 2.4.4).
        """
        attention = MonotonicAttention(16, 4, dropout=0.0)
        with torch.no_grad():
            attention.decay.fill_(-20.0)
        assert torch.all(nn.functional.softplus(attention.decay) > 0)
        with torch.no_grad():
            attention.decay.fill_(-1e3)
        assert torch.all(nn.functional.softplus(attention.decay) >= 0)

    def test_a_larger_decay_rate_discounts_the_distant_past(self) -> None:
        """The whole point of monotonic attention, stated as a measurement."""
        torch.manual_seed(0)
        attention = MonotonicAttention(16, 1, dropout=0.0)
        x = torch.randn(1, 12, 16)
        mask = _causal_mask(12, include_current=True, device=x.device)

        with torch.no_grad():
            attention.decay.fill_(-5.0)  # softplus(-5) ~ 0.0067: almost no decay
            flat = attention(x, x, x, mask)
            attention.decay.fill_(5.0)  # softplus(5) ~ 5.0: sharp decay
            sharp = attention(x, x, x, mask)

        # At the last position the two disagree the most: it has the longest
        # history to discount. Position 0 has none and must be identical.
        assert torch.allclose(flat[0, 0], sharp[0, 0], atol=1e-6)
        assert (flat[0, -1] - sharp[0, -1]).abs().max() > 1e-3

    def test_separate_interaction_embeddings_run(self, batch) -> None:
        model = AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, separate_qa=True, **SMALL)
        assert model(*batch).shape == batch[0].shape

    def test_question_blocks_carry_no_dead_feed_forward(self, model: AKT) -> None:
        """They never apply one, so building it would inflate the cost table."""
        assert all(block.feed_forward is None for block in model.question_encoder)
        assert all(block.feed_forward is not None for block in model.knowledge_retriever)


class TestGradients:
    def test_every_parameter_receives_a_gradient(self, model: AKT, batch) -> None:
        concepts, responses, questions, mask = batch
        predictions, targets, kept = shift_for_next_step(
            model(concepts, responses, questions, mask), responses, mask
        )
        (masked_bce(predictions, targets, kept) + model.regularisation()).backward()

        missing = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and (parameter.grad is None or parameter.grad.abs().sum() == 0)
        ]
        assert missing == [], f"no gradient reached: {missing}"

    def test_gradients_are_finite(self, model: AKT, batch) -> None:
        concepts, responses, questions, mask = batch
        predictions, targets, kept = shift_for_next_step(
            model(concepts, responses, questions, mask), responses, mask
        )
        masked_bce(predictions, targets, kept).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    def test_the_padding_embeddings_stay_zero(self, model: AKT) -> None:
        assert torch.count_nonzero(model.concept_embedding.weight[0]) == 0
        assert torch.count_nonzero(model.concept_variation.weight[0]) == 0
        assert torch.count_nonzero(model.difficulty.weight[0]) == 0


class TestShape:
    def test_heads_must_divide_the_model_width(self) -> None:
        with pytest.raises(ValueError, match="divisible"):
            AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, d_model=30, n_heads=4)

    @pytest.mark.parametrize("n_blocks", [1, 2])
    def test_stacked_blocks_run(self, n_blocks: int, batch) -> None:
        model = AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, n_blocks=n_blocks, **SMALL)
        assert len(model.knowledge_retriever) == n_blocks
        assert model(*batch).shape == batch[0].shape

    def test_kq_same_shares_one_projection(self) -> None:
        shared = AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, kq_same=True, **SMALL)
        apart = AKT(n_concepts=N_CONCEPTS, n_questions=N_QUESTIONS, kq_same=False, **SMALL)
        assert shared.count_parameters() < apart.count_parameters()

    def test_describe_reports_the_rq3_switches(self, model: AKT) -> None:
        described = model.describe()
        assert described["model"] == "akt"
        assert described["use_rasch"] is True
        assert described["monotonic_attention"] is True
        assert described["context_aware_distance"] is True


class TestLearning:
    def test_it_learns_a_trivially_predictable_sequence(self) -> None:
        """A model that cannot fit this has a wiring bug, not a tuning problem."""
        torch.manual_seed(0)
        # Concept 1 is always answered correctly, concept 2 always wrongly.
        concepts = torch.tensor([[1, 2, 1, 2, 1, 2, 1, 2]]).repeat(16, 1)
        responses = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0]]).repeat(16, 1)
        questions = torch.tensor([[3, 4, 3, 4, 3, 4, 3, 4]]).repeat(16, 1)
        mask = torch.ones_like(concepts, dtype=torch.bool)

        model = AKT(n_concepts=3, n_questions=5, **SMALL)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

        losses = []
        for _ in range(120):
            predictions, targets, kept = shift_for_next_step(
                model(concepts, responses, questions, mask), responses, mask
            )
            loss = masked_bce(predictions, targets, kept)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < 0.1, f"did not fit a deterministic pattern: loss {losses[-1]:.3f}"
