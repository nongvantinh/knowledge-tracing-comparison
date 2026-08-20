"""Deep Knowledge Tracing (Piech et al., 2015).

The first of the three generations under study, and the simplest: one recurrent
network over the sequence of (concept, response) pairs, emitting a mastery
probability for *every* concept at each step. The prediction for the next
interaction is read out of that vector at the concept the learner is about to
attempt.

Two details decide whether the numbers come out right:

* **What the readout is indexed by.** DKT's output layer has one unit per
  concept, so predicting step ``t+1`` means taking output ``t`` at index
  ``concept[t+1]``. Reading it at ``concept[t]`` instead is the classic
  implementation slip: it trains fine, the loss falls, and the AUC is quietly
  wrong because the model is scored on a question it was not asked.
* **Which future information is allowed.** Using ``concept[t+1]`` is not
  leakage: a tutoring system knows which exercise it is about to serve; only the
  *response* is unknown. ``BaseKTModel.assert_causal`` encodes exactly that
  distinction -- it perturbs responses, never concepts.

Embedding. The 2015 paper feeds a one-hot vector of the ``2C`` possible
(concept, response) pairs. That is impractical at Junyi's 722 concepts and is
not what the reproduction target uses, so the default is a learned embedding of
the same ``2C`` alphabet; ``use_one_hot=True`` restores the original for a
side-by-side check.
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.base import BaseKTModel
from src.models.registry import register

RNN_TYPES = ("lstm", "gru", "rnn")


@register("dkt")
class DKT(BaseKTModel):
    """Recurrent knowledge tracing over (concept, response) pairs.

    Args:
        n_concepts: Concept vocabulary size **including** the padding slot.
        n_questions: Ignored -- DKT is concept-level. Accepted so the registry
            can construct every model the same way.
        emb_size: Width of the interaction embedding. Ignored when
            ``use_one_hot`` is set, which fixes the input width at ``2 *
            n_concepts``.
        hidden_size: Recurrent state width.
        num_layers: Stacked recurrent layers.
        dropout: Applied to the embedding and to the recurrent output, and
            between layers when ``num_layers > 1``.
        rnn_type: ``lstm`` (paper and default), ``gru`` or ``rnn``. The
            secondary comparison in docs/PLAN.md, task 2.2.2.
        use_one_hot: Feed the original one-hot interaction encoding.

    Raises:
        ValueError: On an unknown ``rnn_type``.
    """

    uses_questions = False

    def __init__(
        self,
        n_concepts: int,
        n_questions: int | None = None,
        *,
        emb_size: int = 100,
        hidden_size: int = 100,
        num_layers: int = 1,
        dropout: float = 0.2,
        rnn_type: str = "lstm",
        use_one_hot: bool = False,
    ) -> None:
        super().__init__(n_concepts, n_questions)
        if rnn_type.lower() not in RNN_TYPES:
            raise ValueError(f"rnn_type must be one of {RNN_TYPES}, got {rnn_type!r}")

        self.rnn_type = rnn_type.lower()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.use_one_hot = use_one_hot

        # The interaction alphabet is (concept, response) -> concept + response * C.
        # Padding lands on 0 because the dataset zeroes responses under padding,
        # so index 0 is only ever reached by a padded step.
        self.n_interactions = 2 * n_concepts
        input_size = self.n_interactions if use_one_hot else emb_size
        self.embedding = (
            None if use_one_hot else nn.Embedding(self.n_interactions, emb_size, padding_idx=0)
        )

        cell = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[self.rnn_type]
        self.rnn = cell(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        # One logit per concept: DKT tracks mastery of every concept at once.
        self.output = nn.Linear(hidden_size, n_concepts)

    def encode(self, concepts: torch.Tensor, responses: torch.Tensor) -> torch.Tensor:
        """Map (concept, response) pairs to recurrent inputs of shape ``(B, L, D)``."""
        interactions = concepts + responses * self.n_concepts
        if self.use_one_hot:
            return nn.functional.one_hot(interactions, self.n_interactions).float()
        assert self.embedding is not None
        return self.dropout(self.embedding(interactions))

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
            The final column has no next step to score and is a placeholder;
            :func:`~src.training.loss.shift_for_next_step` drops it.
        """
        hidden, _ = self.rnn(self.encode(concepts, responses))
        logits = self.output(self.dropout(hidden))  # (B, L, C)

        # Read each step's logit at the concept the learner attempts next. The
        # last position is padded with a repeat of the final concept purely to
        # keep the (B, L) contract; it is never scored.
        next_concepts = torch.cat([concepts[:, 1:], concepts[:, -1:]], dim=1)
        return torch.sigmoid(logits.gather(-1, next_concepts.unsqueeze(-1)).squeeze(-1))
