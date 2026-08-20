"""Tests for GKT (Nakagawa et al., 2019).

Three properties carry the model's claim and none of them shows up in a loss
curve: the prediction is read at the *next* concept, no output depends on a
future response, and a concept the graph leaves isolated is updated only by its
own answers -- the degeneracy that every RQ2 table has to disclose.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.base import BaseKTModel
from src.models.gkt import GKT
from src.models.registry import build_model, get_model_class
from src.training.loss import masked_bce, shift_for_next_step

N_CONCEPTS = 6  # 5 real concepts plus the padding slot


def chain_graph() -> np.ndarray:
    """1 -> 2 -> 3, with 4 and 5 left isolated (no outgoing edge)."""
    matrix = np.zeros((N_CONCEPTS, N_CONCEPTS), dtype=np.float32)
    matrix[1, 2] = 1.0
    matrix[2, 3] = 1.0
    return matrix


@pytest.fixture
def graph() -> np.ndarray:
    return chain_graph()


@pytest.fixture
def model(graph: np.ndarray) -> GKT:
    torch.manual_seed(0)
    return GKT(n_concepts=N_CONCEPTS, adjacency=graph, emb_size=8, hidden_size=8, dropout=0.0)


@pytest.fixture
def batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    concepts = torch.randint(1, N_CONCEPTS, (3, 7))
    responses = torch.randint(0, 2, (3, 7))
    mask = torch.ones(3, 7, dtype=torch.bool)
    return concepts, responses, mask


class TestRegistration:
    def test_gkt_is_reachable_by_name(self) -> None:
        assert get_model_class("gkt") is GKT

    def test_registry_passes_the_adjacency_through_extras(self, graph: np.ndarray) -> None:
        model = build_model("gkt", n_concepts=N_CONCEPTS, adjacency=graph, hidden_size=4)
        assert isinstance(model, GKT)
        assert model.adjacency.shape == (N_CONCEPTS, N_CONCEPTS)

    def test_it_honours_the_shared_contract(self, model: GKT) -> None:
        assert isinstance(model, BaseKTModel)
        assert model.uses_questions is False


class TestGraphHandling:
    def test_a_mismatched_adjacency_is_refused_with_the_fix(self) -> None:
        """Silently broadcasting the wrong graph would corrupt every RQ2 number."""
        with pytest.raises(ValueError, match="build_graph.py"):
            GKT(n_concepts=N_CONCEPTS, adjacency=np.zeros((3, 3), dtype=np.float32))

    def test_the_graph_is_a_buffer_so_it_travels_with_the_checkpoint(self, model: GKT) -> None:
        assert "adjacency" in model.state_dict()
        assert not any(name == "adjacency" for name, _ in model.named_parameters())

    def test_isolated_concepts_are_counted_from_the_tensor_in_use(self, model: GKT) -> None:
        # Concepts 3, 4 and 5 have no outgoing edge in the chain graph.
        assert model.isolated_concepts() == 3

    def test_density_matches_the_graph_builder(self, model: GKT) -> None:
        from src.data.graph_builder import density

        assert model.graph_density() == pytest.approx(density(model.adjacency.numpy()))

    def test_describe_reports_the_graph_for_the_rq2_table(self, model: GKT) -> None:
        described = model.describe()
        assert described["isolated_concepts"] == 3
        assert "graph_density" in described

    def test_no_adjacency_gives_an_edgeless_graph(self) -> None:
        model = GKT(n_concepts=N_CONCEPTS, adjacency=None, hidden_size=4)
        assert float(model.adjacency.sum()) == 0.0
        assert model.isolated_concepts() == N_CONCEPTS - 1

    def test_a_torch_adjacency_is_accepted_and_copied(self, graph: np.ndarray) -> None:
        source = torch.from_numpy(graph)
        model = GKT(n_concepts=N_CONCEPTS, adjacency=source, hidden_size=4)
        source[1, 2] = 99.0
        assert float(model.adjacency[1, 2]) == 1.0


class TestForward:
    def test_returns_one_probability_per_step(self, model: GKT, batch) -> None:
        concepts, responses, mask = batch
        out = model(concepts, responses, None, mask)
        assert out.shape == concepts.shape
        assert torch.all((out >= 0) & (out <= 1))

    def test_accepts_and_ignores_question_ids(self, model: GKT, batch) -> None:
        concepts, responses, mask = batch
        questions = torch.randint(1, 40, concepts.shape)
        assert torch.equal(
            model(concepts, responses, None, mask), model(concepts, responses, questions, mask)
        )

    def test_padded_steps_do_not_crash_the_embedding(self, model: GKT) -> None:
        concepts = torch.tensor([[2, 3, 0, 0]])
        responses = torch.tensor([[1, 0, 0, 0]])
        mask = torch.tensor([[True, True, False, False]])
        assert torch.isfinite(model(concepts, responses, None, mask)).all()

    def test_prediction_tracks_the_next_concept(self, model: GKT) -> None:
        """Reading at concept[t] instead trains fine and scores the wrong question."""
        model.eval()
        responses = torch.tensor([[1, 1, 1]])
        with torch.no_grad():
            before = model(torch.tensor([[1, 2, 3]]), responses)
            after = model(torch.tensor([[1, 4, 3]]), responses)
        assert not torch.isclose(before[0, 0], after[0, 0], atol=1e-6)


class TestCausality:
    def test_passes_the_shared_causality_check(self, model: GKT) -> None:
        model.assert_causal()

    def test_a_future_response_cannot_move_an_earlier_prediction(self, model: GKT) -> None:
        model.eval()
        concepts = torch.tensor([[1, 2, 3, 1, 2]])
        responses = torch.tensor([[1, 0, 1, 0, 1]])
        flipped = responses.clone()
        flipped[0, -1] = 0
        with torch.no_grad():
            before = model(concepts, responses)
            after = model(concepts, flipped)
        assert torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6)

    def test_a_past_response_does_move_later_predictions(self, model: GKT) -> None:
        model.eval()
        concepts = torch.tensor([[1, 2, 3, 1, 2]])
        responses = torch.tensor([[1, 0, 1, 0, 1]])
        flipped = responses.clone()
        flipped[0, 0] = 0
        with torch.no_grad():
            before = model(concepts, responses)
            after = model(concepts, flipped)
        assert not torch.allclose(before[:, 1:], after[:, 1:], atol=1e-6)


class TestMessagePassing:
    """The graph must actually move information, and only where it has an edge."""

    def test_answering_a_concept_updates_its_graph_neighbour(self, model: GKT) -> None:
        model.eval()
        state = torch.zeros(1, N_CONCEPTS, model.hidden_size)
        concept_term = model.neighbour_from_concept(model.concept_embedding.weight).unsqueeze(0)
        interaction = model.interaction_embedding(torch.tensor([1 + 1 * N_CONCEPTS]))

        with torch.no_grad():
            updated = model._step(state, torch.tensor([1]), interaction, concept_term)

        assert not torch.allclose(updated[0, 1], state[0, 1])  # the answered concept
        assert not torch.allclose(updated[0, 2], state[0, 2])  # 1 -> 2 exists

    def test_a_concept_the_graph_does_not_reach_keeps_its_state_exactly(self, model: GKT) -> None:
        """A plain GRU fed zeros would still drift it, blurring the DKT degeneracy."""
        model.eval()
        state = torch.randn(1, N_CONCEPTS, model.hidden_size)
        concept_term = model.neighbour_from_concept(model.concept_embedding.weight).unsqueeze(0)
        interaction = model.interaction_embedding(torch.tensor([1 + 1 * N_CONCEPTS]))

        with torch.no_grad():
            updated = model._step(state, torch.tensor([1]), interaction, concept_term)

        for unreachable in (3, 4, 5):  # 1 -> 2 only
            assert torch.equal(updated[0, unreachable], state[0, unreachable])

    def test_an_edgeless_graph_updates_only_the_answered_concept(self) -> None:
        """This is the per-concept DKT that isolated nodes degenerate to."""
        model = GKT(n_concepts=N_CONCEPTS, adjacency=None, hidden_size=4, dropout=0.0).eval()
        state = torch.randn(1, N_CONCEPTS, 4)
        concept_term = model.neighbour_from_concept(model.concept_embedding.weight).unsqueeze(0)
        interaction = model.interaction_embedding(torch.tensor([2 + 1 * N_CONCEPTS]))

        with torch.no_grad():
            updated = model._step(state, torch.tensor([2]), interaction, concept_term)

        moved = [k for k in range(N_CONCEPTS) if not torch.equal(updated[0, k], state[0, k])]
        assert moved == [2]

    def test_the_edge_weight_is_actually_used(self, graph: np.ndarray) -> None:
        torch.manual_seed(0)
        model = GKT(n_concepts=N_CONCEPTS, adjacency=graph, hidden_size=4, dropout=0.0).eval()
        state = torch.randn(1, N_CONCEPTS, 4)
        concept_term = model.neighbour_from_concept(model.concept_embedding.weight).unsqueeze(0)
        interaction = model.interaction_embedding(torch.tensor([1 + 1 * N_CONCEPTS]))

        def neighbour_state(weight: float) -> torch.Tensor:
            model.adjacency[1, 2] = weight
            with torch.no_grad():
                return model._step(state, torch.tensor([1]), interaction, concept_term)[0, 2]

        assert not torch.allclose(neighbour_state(0.1), neighbour_state(1.0), atol=1e-5)

    def test_edge_presence_matters_far_more_than_edge_weight(self, graph: np.ndarray) -> None:
        """Pinned deliberately: it shapes how RQ2's pruning sweep must be read.

        The message is scaled by the edge weight, but a GRU fed a near-zero
        message still moves its state, so a 0.01-weight edge shifts a neighbour
        almost as much as a 1.0-weight edge -- while weight 0 leaves it
        untouched. Pruning an edge away is therefore a step change, not a
        gentle attenuation, and an RQ2 curve over pruning thresholds measures
        how many edges survive far more than how strong they are.
        """
        torch.manual_seed(0)
        model = GKT(n_concepts=N_CONCEPTS, adjacency=graph, hidden_size=4, dropout=0.0).eval()
        state = torch.randn(1, N_CONCEPTS, 4)
        concept_term = model.neighbour_from_concept(model.concept_embedding.weight).unsqueeze(0)
        interaction = model.interaction_embedding(torch.tensor([1 + 1 * N_CONCEPTS]))

        def travel(weight: float) -> float:
            model.adjacency[1, 2] = weight
            with torch.no_grad():
                updated = model._step(state, torch.tensor([1]), interaction, concept_term)
            return float((updated[0, 2] - state[0, 2]).abs().sum())

        assert travel(0.0) == 0.0
        assert travel(0.01) > 0.5 * travel(1.0)


class TestGradients:
    def test_every_parameter_receives_a_gradient(self, model: GKT, batch) -> None:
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

    def test_gradients_are_finite(self, model: GKT, batch) -> None:
        concepts, responses, mask = batch
        predictions, targets, kept = shift_for_next_step(
            model(concepts, responses, None, mask), responses, mask
        )
        masked_bce(predictions, targets, kept).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    def test_the_graph_is_not_trained(self, model: GKT, batch) -> None:
        """RQ2's independent variable must not move during training."""
        concepts, responses, mask = batch
        predictions, targets, kept = shift_for_next_step(
            model(concepts, responses, None, mask), responses, mask
        )
        masked_bce(predictions, targets, kept).backward()
        assert model.adjacency.grad is None


class TestGraphVariants:
    @pytest.mark.parametrize(
        "builder",
        [
            pytest.param(lambda n: np.ones((n, n), dtype=np.float32) / n, id="dense"),
            pytest.param(lambda n: chain_graph(), id="sparse-chain"),
            pytest.param(lambda n: np.zeros((n, n), dtype=np.float32), id="edgeless"),
        ],
    )
    def test_every_graph_shape_runs(self, builder, batch) -> None:
        model = GKT(n_concepts=N_CONCEPTS, adjacency=builder(N_CONCEPTS), hidden_size=4)
        assert model(*batch[:2], None, batch[2]).shape == batch[0].shape


class TestLearning:
    def test_it_learns_a_trivially_predictable_sequence(self) -> None:
        """A model that cannot fit this has a wiring bug, not a tuning problem."""
        torch.manual_seed(0)
        concepts = torch.tensor([[1, 2, 1, 2, 1, 2, 1, 2]]).repeat(16, 1)
        responses = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0]]).repeat(16, 1)
        mask = torch.ones_like(concepts, dtype=torch.bool)

        model = GKT(n_concepts=3, adjacency=None, emb_size=16, hidden_size=16, dropout=0.0)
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

        assert losses[-1] < 0.15, f"did not fit a deterministic pattern: loss {losses[-1]:.3f}"
