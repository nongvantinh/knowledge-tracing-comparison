"""Graph-based Knowledge Tracing (Nakagawa et al., 2019).

Where DKT keeps one recurrent state for the whole learner, GKT keeps **one state
per concept** and moves information between them along a knowledge graph. A
learner answering concept ``i`` updates ``i`` itself and, through the graph, the
concepts reachable from it. That is the whole hypothesis under test in RQ2: if
the graph carries real structure, evidence about one concept should sharpen
predictions about its neighbours.

Reading a result on this model needs two facts about the graph, both of which
:func:`src.data.graph_builder.describe` reports and every RQ2 table must print:

* **Isolated concepts make GKT degenerate into DKT.** A concept with no outgoing
  edge sends no message, so answering it updates only its own state. On Junyi's
  expert graphs that is 33% and 51% of concepts; a result there is "GKT on the
  connected part plus per-concept DKT on the rest", not "GKT with an expert
  graph". :meth:`isolated_concepts` reports the count from the model itself so
  the number reaching the report comes from the tensor actually trained on.
* **Density decides cost, not just quality.** The dense variant makes every
  concept a neighbour of every other, so each step touches the full ``(B, C, d)``
  state. On Junyi's 722 concepts that is the memory ceiling, not the graph
  matrix -- the activations kept for backpropagation through 200 steps are.

Update rule (paper section 4): aggregate the answered concept's state with the
interaction embedding, pass self- and neighbour-messages through separate MLPs,
gate the neighbour message by the edge weight, then apply a shared GRU cell. A
concept that receives no message keeps its previous state exactly -- a plain GRU
would still drift it, which would quietly blur the distinction the isolated-node
argument above depends on.

One consequence of that rule shapes how RQ2's pruning sweep must be read. The
message is scaled by the edge weight, but a GRU fed a *near*-zero message still
moves its state, so an edge of weight 0.01 shifts a neighbour almost as much as
an edge of weight 1.0 -- while weight 0 leaves it untouched entirely. Removing an
edge is therefore a step change rather than a gentle attenuation, and an AUC
curve over pruning thresholds measures how many edges survive far more than how
strong the survivors are. ``tests/test_gkt.py`` pins this behaviour so it cannot
drift silently.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.models.base import BaseKTModel
from src.models.registry import register


@register("gkt")
class GKT(BaseKTModel):
    """Per-concept state updated by message passing over a knowledge graph.

    Args:
        n_concepts: Concept vocabulary size **including** the padding slot.
            Must match the adjacency matrix.
        n_questions: Ignored -- GKT is concept-level.
        adjacency: ``(C, C)`` row-normalised weights, where ``A[i, k]`` is the
            strength of the edge from ``i`` to ``k``. Built by
            :mod:`src.data.graph_builder`. ``None`` gives an edgeless graph,
            which is the degenerate per-concept DKT and is useful only in tests.
        emb_size: Width of the interaction and concept embeddings.
        hidden_size: Width of each concept's state.
        dropout: Applied to embeddings and to the prediction head.
        freeze_graph: Keep the adjacency fixed. Learning it is a different
            research question (docs/PLAN.md, Phase 5) and would make RQ2's
            independent variable move during training.

    Raises:
        ValueError: If ``adjacency`` is not ``(n_concepts, n_concepts)``.
    """

    uses_questions = False
    needs_graph = True

    #: Registered as a buffer; annotated here so type checkers know it is a
    #: tensor rather than the ``Tensor | Module`` that ``nn.Module`` exposes.
    adjacency: torch.Tensor

    def __init__(
        self,
        n_concepts: int,
        n_questions: int | None = None,
        *,
        adjacency: np.ndarray | torch.Tensor | None = None,
        emb_size: int = 100,
        hidden_size: int = 100,
        dropout: float = 0.2,
        freeze_graph: bool = True,
    ) -> None:
        super().__init__(n_concepts, n_questions)
        self.hidden_size = hidden_size
        self.emb_size = emb_size

        matrix = self._as_tensor(adjacency, n_concepts)
        # A buffer, not a parameter: it moves with .to(device) and is saved in
        # the checkpoint, so a run always records the graph it actually used.
        self.register_buffer("adjacency", matrix)
        self.freeze_graph = freeze_graph

        # Interaction alphabet is (concept, response); padding lands on index 0
        # because the dataset zeroes responses under padding.
        self.n_interactions = 2 * n_concepts
        self.interaction_embedding = nn.Embedding(self.n_interactions, emb_size, padding_idx=0)
        self.concept_embedding = nn.Embedding(n_concepts, emb_size, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        # f_self: what the answered concept learns about itself.
        self.self_message = nn.Sequential(
            nn.Linear(hidden_size + emb_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # f_neighbour: what a neighbour learns from the answered concept. The
        # first layer is written as three affine pieces rather than one Linear
        # over a concatenation. They are mathematically identical -- W[a;b;c] =
        # Wa·a + Wb·b + Wc·c -- but the source term is (B, H) instead of
        # (B, C, H) and the concept-identity term is constant across the whole
        # run, so the per-step work drops without changing a single output.
        self.neighbour_from_source = nn.Linear(hidden_size + emb_size, hidden_size)
        self.neighbour_from_state = nn.Linear(hidden_size, hidden_size, bias=False)
        self.neighbour_from_concept = nn.Linear(emb_size, hidden_size, bias=False)
        self.neighbour_out = nn.Linear(hidden_size, hidden_size)
        self.update = nn.GRUCell(hidden_size, hidden_size)
        self.predict = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    @staticmethod
    def _as_tensor(adjacency: np.ndarray | torch.Tensor | None, n_concepts: int) -> torch.Tensor:
        if adjacency is None:
            return torch.zeros(n_concepts, n_concepts, dtype=torch.float32)
        matrix = (
            adjacency.detach().clone().float()
            if isinstance(adjacency, torch.Tensor)
            else torch.as_tensor(np.asarray(adjacency), dtype=torch.float32)
        )
        if matrix.shape != (n_concepts, n_concepts):
            raise ValueError(
                f"adjacency must be ({n_concepts}, {n_concepts}) to match the concept "
                f"vocabulary, got {tuple(matrix.shape)}. Rebuild it with "
                f"scripts/build_graph.py against the same processed dataset."
            )
        return matrix

    # -- graph introspection, reported alongside every RQ2 result -------------

    def isolated_concepts(self) -> int:
        """Concepts with no outgoing edge, where GKT degenerates into DKT."""
        core = self.adjacency[1:, 1:]
        return int((core > 0).sum(dim=1).eq(0).sum())

    def graph_density(self) -> float:
        core = self.adjacency[1:, 1:]
        n_nodes = core.shape[0]
        return float((core > 0).sum()) / (n_nodes * n_nodes) if n_nodes else 0.0

    def describe(self) -> dict[str, object]:
        return {
            **super().describe(),
            "graph_density": round(self.graph_density(), 6),
            "isolated_concepts": self.isolated_concepts(),
        }

    # -- one time step --------------------------------------------------------

    def _step(
        self,
        state: torch.Tensor,
        concept: torch.Tensor,
        interaction: torch.Tensor,
        concept_term: torch.Tensor,
    ) -> torch.Tensor:
        """Update every concept's state after one answered interaction.

        Args:
            state: ``(B, C, H)`` current per-concept states.
            concept: ``(B,)`` the concept just answered.
            interaction: ``(B, E)`` embedding of the (concept, response) pair.
            concept_term: ``(1, C, H)`` the concept-identity contribution to the
                neighbour message, hoisted out of the loop because it does not
                depend on the state.

        Returns:
            ``(B, C, H)`` updated states.
        """
        batch, n_concepts, hidden = state.shape
        rows = torch.arange(batch, device=state.device)

        answered_state = state[rows, concept]  # (B, H)
        source = torch.cat([answered_state, interaction], dim=-1)  # (B, H + E)
        self_message = self.self_message(source)

        # Neighbour message for every concept k: what it learns from the
        # answered concept i, given both states and both concept identities.
        hidden_message = (
            self.neighbour_from_source(source).unsqueeze(1)  # (B, 1, H), broadcast over C
            + self.neighbour_from_state(state)  # (B, C, H)
            + concept_term  # (1, C, H), constant across steps
        )
        messages = self.neighbour_out(torch.relu(hidden_message))  # (B, C, H)

        # Gate by edge weight: a concept the graph does not connect to receives
        # nothing, and an all-zero row is exactly the isolated-node case.
        weights = self.adjacency[concept]  # (B, C)
        messages = messages * weights.unsqueeze(-1)
        messages[rows, concept] = self_message

        updated = self.update(messages.reshape(-1, hidden), state.reshape(-1, hidden)).view(
            batch, n_concepts, hidden
        )

        # Only concepts that actually received a message move. A GRU fed zeros
        # still drifts its state, which would make an isolated concept look
        # updated and blur the degeneracy argument in this module's docstring.
        touched = weights > 0
        touched[rows, concept] = True
        return torch.where(touched.unsqueeze(-1), updated, state)

    def forward(
        self,
        concepts: torch.Tensor,
        responses: torch.Tensor,
        questions: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Probability of answering the *next* interaction correctly.

        Returns:
            ``(B, L)`` probabilities where position ``t`` scores step ``t+1``.
            The last column has no next step and is dropped by
            :func:`~src.training.loss.shift_for_next_step`.
        """
        batch, length = concepts.shape
        interactions = self.dropout(
            self.interaction_embedding(concepts + responses * self.n_concepts)
        )
        state = concepts.new_zeros(
            (batch, self.n_concepts, self.hidden_size), dtype=interactions.dtype
        )

        # The concept each step must predict. The final position repeats its own
        # concept purely to keep the (B, L) contract; it is never scored.
        next_concepts = torch.cat([concepts[:, 1:], concepts[:, -1:]], dim=1)

        # Constant across every step of every sequence: compute it once.
        concept_term = self.neighbour_from_concept(self.concept_embedding.weight).unsqueeze(0)

        logits = []
        rows = torch.arange(batch, device=concepts.device)
        for step in range(length):
            state = self._step(state, concepts[:, step], interactions[:, step], concept_term)
            # Read the prediction at the concept the learner attempts next.
            logits.append(self.predict(state[rows, next_concepts[:, step]]).squeeze(-1))

        return torch.sigmoid(torch.stack(logits, dim=1))
