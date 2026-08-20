"""Attentive Knowledge Tracing (Ghosh, Heffernan & Lan, 2020).

The third generation under study, and the only one that abandons a running
state. DKT compresses the whole history into one recurrent vector and GKT into
one vector per concept; AKT keeps every past interaction and decides at each
step which of them matter, through attention. Two ideas make that work for
knowledge tracing rather than for language:

* **Monotonic attention.** Plain self-attention has no notion of forgetting: an
  exercise answered 300 steps ago competes on equal terms with the previous
  one. AKT multiplies each attention score by ``exp(-theta * d(t, tau))``, with
  ``theta`` learned per head, so relevance decays with distance. Crucially the
  distance is *context-aware*: it is the positional gap re-weighted by how much
  attention mass sits between the two positions, so a stretch of exercises the
  learner skimmed counts for less than a stretch they engaged with.
* **Rasch embeddings.** Every question of a concept gets the concept's
  embedding plus a scalar difficulty times a concept-variation vector:
  ``x_t = c_{c_t} + mu_{q_t} * d_{c_t}``. This is what lets AKT work at question
  level -- 17,751 questions on ASSISTments2009 -- without one free vector per
  question, which would not train on the tail of questions seen a handful of
  times. It is also why this is the only model here that reads ``questions``.

Three structural details are easy to get wrong and are pinned by
``tests/test_akt.py``:

**Output alignment.** AKT natively predicts step ``t`` from question ``x_t``
plus interactions strictly before ``t``: the question about to be served is
known, only the response is not. This project's shared contract is different --
position ``t`` scores step ``t+1`` (:class:`~src.models.base.BaseKTModel`) --
so :meth:`forward` computes the native prediction and shifts it left by one at
the very end. Doing it there, rather than by feeding shifted inputs, keeps the
attention blocks identical to the paper and leaves one obvious line to check.

**Three attention stacks, two masks.** The question encoder attends over
``tau <= t`` (a question may look at itself). The knowledge encoder does the
same over interactions. The knowledge retriever, which is what actually reaches
the prediction head, attends over ``tau < t`` strictly -- it must never see the
response it is predicting -- and its first position, having no history at all,
is zeroed rather than left to a softmax over an entirely masked row.

**The L2 penalty is per batch, not per parameter.** Ghosh et al. regularise the
difficulty values *used in the batch*, not the whole embedding table, so the
term depends on which questions appeared. :meth:`forward` stores it and
:meth:`regularisation` returns it, which is what keeps the trainer's
``loss + model.regularisation()`` line model agnostic.

Padding needs no attention mask of its own. Sequences are padded on the right
and every mask here is causal, so a real position attends only to real ones;
padded positions do produce values, and the loss mask discards them.

RQ3 ablates the two ideas independently, so both are switches rather than
assumptions: ``use_rasch`` drops to a plain concept embedding, and
``monotonic_attention`` drops to ordinary scaled dot-product attention.
``distance_decay`` sits between them -- it keeps the exponential decay but
measures distance as the raw positional gap, isolating how much of AKT's gain
comes from being *context*-aware rather than merely from forgetting.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.models.base import BaseKTModel
from src.models.registry import register

#: Score assigned to a masked attention position before the softmax. Large
#: enough to vanish in float32, finite so that a fully masked row yields a
#: uniform distribution rather than NaN -- that row exists, at position 0 of the
#: knowledge retriever, and is zeroed explicitly instead.
MASKED_SCORE = -1e9

#: Clamp bounds on the monotonic decay factor, following the released
#: implementation. Without them a large learned ``theta`` underflows to zero and
#: the softmax sees an all-zero row.
DECAY_MIN, DECAY_MAX = 1e-5, 1e5


def _causal_mask(length: int, *, include_current: bool, device: torch.device) -> torch.Tensor:
    """``(1, 1, L, L)`` bool mask, ``True`` where attention is allowed.

    Args:
        length: Sequence length.
        include_current: Allow position ``t`` to attend to itself. The question
            and knowledge encoders do; the knowledge retriever must not, since
            interaction ``t`` contains the response being predicted.
    """
    allowed = torch.ones(length, length, dtype=torch.bool, device=device)
    return torch.tril(allowed, diagonal=0 if include_current else -1)[None, None]


class MonotonicAttention(nn.Module):
    """Multi-head attention whose scores decay with context-aware distance.

    Args:
        d_model: Model width; split evenly across heads.
        n_heads: Number of heads. Each learns its own decay rate, so one head
            can stay near-uniform while another looks only at the recent past.
        dropout: Applied to the attention weights.
        kq_same: Share one projection between queries and keys, as the paper's
            released configuration does for most datasets.
        monotonic: Apply the exponential decay at all. ``False`` gives ordinary
            scaled dot-product attention (RQ3's ablation).
        context_aware: Weight the positional gap by the attention mass lying
            between the two positions. ``False`` uses the raw gap ``|t - tau|``.
            Ignored when ``monotonic`` is ``False``.

    Raises:
        ValueError: If ``d_model`` is not divisible by ``n_heads``.
    """

    #: ``None`` when the decay is ablated; annotated so type checkers do not see
    #: the ``Tensor | Module`` union ``nn.Module`` exposes for attributes.
    decay: nn.Parameter | None

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        kq_same: bool = True,
        monotonic: bool = True,
        context_aware: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.kq_same = kq_same
        self.monotonic = monotonic
        self.context_aware = context_aware

        self.value_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        # With kq_same the query reuses the key projection, so there is one
        # fewer matrix to learn and queries and keys live in the same space.
        self.query_projection = self.key_projection if kq_same else nn.Linear(d_model, d_model)
        self.out_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Softplus keeps the decay rate positive however the optimiser moves it,
        # so attention can never *grow* with distance.
        self.register_parameter("decay", nn.Parameter(torch.zeros(n_heads)) if monotonic else None)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_head).transpose(1, 2)

    def _distance(self, scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Context-aware distance ``d(t, tau)``, detached from the graph.

        The paper defines ``d(t, tau) = |t - tau| * sum_{t' > tau} gamma_{t,t'}``
        where ``gamma`` is the ordinary softmax attention. Following the released
        implementation the whole term is a constant with respect to the
        gradient: it shapes *where* attention looks, and letting it receive
        gradients too would turn the decay into a second, unintended attention
        mechanism.
        """
        length = scores.shape[-1]
        positions = torch.arange(length, device=scores.device, dtype=scores.dtype)
        gap = (positions[:, None] - positions[None, :]).abs()[None, None]
        if not self.context_aware:
            return gap.expand_as(scores)

        with torch.no_grad():
            allowed = mask.to(scores.dtype)
            gamma = torch.softmax(scores.masked_fill(~mask, MASKED_SCORE), dim=-1) * allowed
            # Attention mass strictly after tau, for each query t: the total
            # minus the cumulative sum up to and including tau.
            after = gamma.sum(dim=-1, keepdim=True) - gamma.cumsum(dim=-1)
            return (after * gap).clamp(min=0.0).sqrt()

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor,
        *,
        zero_first: bool = False,
    ) -> torch.Tensor:
        """Attend over the allowed positions.

        Args:
            query: ``(B, L, D)``.
            key: ``(B, L, D)``.
            value: ``(B, L, D)``.
            mask: ``(1, 1, L, L)`` bool, ``True`` where attention is allowed.
            zero_first: Return zeros at position 0. Used by the knowledge
                retriever, whose first position has no permitted key at all;
                without it the softmax over a fully masked row spreads weight
                uniformly and the position returns an average of the future.

        Returns:
            ``(B, L, D)``.
        """
        q = self._split(self.query_projection(query))
        k = self._split(self.key_projection(key))
        v = self._split(self.value_projection(value))

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)

        if self.decay is not None:
            distance = self._distance(scores, mask)
            rate = -nn.functional.softplus(self.decay).view(1, self.n_heads, 1, 1)
            scores = scores * (distance * rate).exp().clamp(DECAY_MIN, DECAY_MAX)

        weights = torch.softmax(scores.masked_fill(~mask, MASKED_SCORE), dim=-1)
        attended = self.dropout(weights) @ v

        if zero_first:
            attended = torch.cat([torch.zeros_like(attended[:, :, :1]), attended[:, :, 1:]], dim=2)

        batch, _, length, _ = attended.shape
        merged = attended.transpose(1, 2).reshape(batch, length, self.d_model)
        return self.out_projection(merged)


class TransformerBlock(nn.Module):
    """Attention plus feed-forward, both residual and post-normalised.

    Post-normalisation (add, then LayerNorm) rather than the pre-norm variant
    now common elsewhere: this follows the released AKT implementation, and the
    published numbers this project reproduces were obtained with it.

    Args:
        d_model: Model width.
        d_ff: Feed-forward width.
        n_heads: Attention heads.
        dropout: Applied to attention weights, to the feed-forward hidden layer,
            and to both residual branches.
        kq_same: Share the query and key projections.
        monotonic: Enable the distance decay.
        context_aware: Use the context-aware distance rather than the raw gap.
        use_feed_forward: Build the feed-forward branch at all. The paper's
            question blocks do without it and leave that work to the retriever
            block following each of them; not building it keeps those weights
            out of the parameter count Chapter 4 compares.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_heads: int,
        dropout: float,
        *,
        kq_same: bool = True,
        monotonic: bool = True,
        context_aware: bool = True,
        use_feed_forward: bool = True,
    ) -> None:
        super().__init__()
        self.attention = MonotonicAttention(
            d_model,
            n_heads,
            dropout,
            kq_same=kq_same,
            monotonic=monotonic,
            context_aware=context_aware,
        )
        self.norm_attention = nn.LayerNorm(d_model)
        self.dropout_attention = nn.Dropout(dropout)

        self.feed_forward = (
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
            )
            if use_feed_forward
            else None
        )
        self.norm_feed_forward = nn.LayerNorm(d_model) if use_feed_forward else None
        self.dropout_feed_forward = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor,
        *,
        zero_first: bool = False,
    ) -> torch.Tensor:
        """Run one block."""
        attended = self.attention(query, key, value, mask, zero_first=zero_first)
        hidden = self.norm_attention(query + self.dropout_attention(attended))
        if self.feed_forward is None or self.norm_feed_forward is None:
            return hidden
        return self.norm_feed_forward(hidden + self.dropout_feed_forward(self.feed_forward(hidden)))


@register("akt")
class AKT(BaseKTModel):
    """Context-aware attentive knowledge tracing.

    Args:
        n_concepts: Concept vocabulary size **including** the padding slot.
        n_questions: Question vocabulary size including padding. Required when
            ``use_rasch`` is set, since the difficulty scalar is per question.
        d_model: Width of every embedding and attention block.
        d_ff: Feed-forward width inside each block.
        n_blocks: Question-encoder / retriever pairs, and knowledge-encoder
            blocks. One pair reproduces the paper's released configuration.
        n_heads: Attention heads per block.
        dropout: Applied throughout.
        final_fc_dim: Width of the first prediction-head layer.
        kq_same: Share the query and key projections.
        use_rasch: Use the Rasch question embedding. ``False`` falls back to a
            plain concept embedding, which is RQ3's question-level ablation.
        monotonic_attention: Apply the exponential distance decay. ``False``
            gives ordinary scaled dot-product attention.
        distance_decay: Measure distance as the context-aware quantity from the
            paper rather than the raw positional gap. Ignored when
            ``monotonic_attention`` is off.
        l2_reg: Coefficient on the squared question difficulties used in the
            batch. Zero disables the penalty.
        separate_qa: Give each (concept, response) pair its own interaction
            embedding rather than adding a shared response embedding to the
            concept embedding. The paper's released default is ``False``,
            because two response vectors shared across all concepts train on far
            more data than ``2C`` separate ones.

    Raises:
        ValueError: If ``use_rasch`` is set without a question vocabulary.
    """

    uses_questions = True
    needs_graph = False

    def __init__(
        self,
        n_concepts: int,
        n_questions: int | None = None,
        *,
        d_model: int = 256,
        d_ff: int = 1024,
        n_blocks: int = 1,
        n_heads: int = 8,
        dropout: float = 0.05,
        final_fc_dim: int = 512,
        kq_same: bool = True,
        use_rasch: bool = True,
        monotonic_attention: bool = True,
        distance_decay: bool = True,
        l2_reg: float = 1e-5,
        separate_qa: bool = False,
    ) -> None:
        super().__init__(n_concepts, n_questions)
        if use_rasch and not n_questions:
            raise ValueError(
                "use_rasch needs a question vocabulary: the Rasch embedding is "
                "concept + difficulty(question) * variation(concept). Either pass "
                "n_questions, or set use_rasch: false in the config to run the "
                "concept-level ablation."
            )

        self.d_model = d_model
        self.use_rasch = use_rasch
        self.separate_qa = separate_qa
        self.l2_reg = l2_reg
        self.monotonic_attention = monotonic_attention
        self.distance_decay = distance_decay

        self.n_interactions = 2 * n_concepts
        self.concept_embedding = nn.Embedding(n_concepts, d_model, padding_idx=0)
        # Without separate_qa the interaction embedding holds just two vectors,
        # "answered correctly" and "answered incorrectly", added to the concept
        # embedding. Index 0 is a real value here, not padding, which is why
        # this table alone has no padding_idx.
        self.n_interaction_slots = self.n_interactions if separate_qa else 2
        self.interaction_embedding = nn.Embedding(
            self.n_interaction_slots, d_model, padding_idx=0 if separate_qa else None
        )

        if use_rasch:
            # mu_q: one scalar per question. The variation vectors say how far a
            # question of this concept -- or this concept-response pair -- may
            # move from the concept's own vector.
            self.difficulty = nn.Embedding(int(n_questions or 1), 1, padding_idx=0)
            self.concept_variation = nn.Embedding(n_concepts, d_model, padding_idx=0)
            self.interaction_variation = nn.Embedding(
                self.n_interaction_slots, d_model, padding_idx=0 if separate_qa else None
            )

        def block(*, use_feed_forward: bool = True) -> TransformerBlock:
            return TransformerBlock(
                d_model,
                d_ff,
                n_heads,
                dropout,
                kq_same=kq_same,
                monotonic=monotonic_attention,
                context_aware=distance_decay,
                use_feed_forward=use_feed_forward,
            )

        self.knowledge_encoder = nn.ModuleList(block() for _ in range(n_blocks))
        self.question_encoder = nn.ModuleList(
            block(use_feed_forward=False) for _ in range(n_blocks)
        )
        self.knowledge_retriever = nn.ModuleList(block() for _ in range(n_blocks))

        # The head sees the retrieved knowledge *and* the question being asked,
        # which is how a hard question and an easy one get different predictions
        # out of the same knowledge state.
        self.predict = nn.Sequential(
            nn.Linear(2 * d_model, final_fc_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(final_fc_dim, final_fc_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(final_fc_dim // 2, 1),
        )

        # Set by forward; see the module docstring on why the penalty is per
        # batch rather than per parameter.
        self._penalty: torch.Tensor | None = None

    # -- embeddings -----------------------------------------------------------

    def _interaction_index(self, concepts: torch.Tensor, responses: torch.Tensor) -> torch.Tensor:
        if self.separate_qa:
            return concepts + responses * self.n_concepts
        return responses.clamp(0, 1)

    def embed(
        self,
        concepts: torch.Tensor,
        responses: torch.Tensor,
        questions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the question and interaction embeddings.

        Returns:
            ``(x, y, penalty)``: ``(B, L, D)`` question embeddings, ``(B, L, D)``
            interaction embeddings, and the scalar L2 term on the difficulties
            this batch actually used.
        """
        concept_vector = self.concept_embedding(concepts)
        interaction_index = self._interaction_index(concepts, responses)
        interaction_vector = self.interaction_embedding(interaction_index)
        if not self.separate_qa:
            interaction_vector = interaction_vector + concept_vector

        if not self.use_rasch or questions is None:
            zero = torch.zeros((), device=concept_vector.device, dtype=concept_vector.dtype)
            return concept_vector, interaction_vector, zero

        difficulty = self.difficulty(questions)  # (B, L, 1)
        variation = self.concept_variation(concepts)
        question_vector = concept_vector + difficulty * variation

        interaction_variation = self.interaction_variation(interaction_index)
        # With a shared response embedding the interaction must also carry the
        # concept's own variation, or the difficulty signal would reach the
        # question side only (Ghosh et al., 2020, eq. 3).
        if not self.separate_qa:
            interaction_variation = interaction_variation + variation
        interaction_vector = interaction_vector + difficulty * interaction_variation

        return question_vector, interaction_vector, (difficulty**2).sum() * self.l2_reg

    # -- the three attention stacks ------------------------------------------

    def _encode(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Run the paper's three stacks and return ``(B, L, D)`` knowledge states."""
        length = x.shape[1]
        with_current = _causal_mask(length, include_current=True, device=x.device)
        strictly_past = _causal_mask(length, include_current=False, device=x.device)

        for block in self.knowledge_encoder:
            y = block(y, y, y, with_current)

        for question_block, retrieve_block in zip(
            self.question_encoder, self.knowledge_retriever, strict=True
        ):
            # Question self-attention. These blocks are built without a
            # feed-forward branch; the retriever below supplies it, as in the
            # released implementation.
            x = question_block(x, x, x, with_current)
            # Queries and keys are questions, values are interactions: "which of
            # the exercises I have already answered resemble the one in front of
            # me?" Strictly past, because interaction t holds the answer.
            x = retrieve_block(x, x, y, strictly_past, zero_first=True)
        return x

    # -- inference ------------------------------------------------------------

    def regularisation(self) -> torch.Tensor:
        """L2 on the question difficulties seen in the most recent forward pass."""
        if self._penalty is None:
            return torch.zeros((), device=self.device)
        return self._penalty

    def describe(self) -> dict[str, object]:
        return {
            **super().describe(),
            "use_rasch": self.use_rasch,
            "monotonic_attention": self.monotonic_attention,
            "context_aware_distance": self.monotonic_attention and self.distance_decay,
        }

    def forward(
        self,
        concepts: torch.Tensor,
        responses: torch.Tensor,
        questions: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Probability of answering the *next* interaction correctly.

        Returns:
            ``(B, L)`` probabilities where position ``t`` scores step ``t+1``,
            matching the shared contract. The final column has no next step and
            is dropped by :func:`~src.training.loss.shift_for_next_step`.
        """
        x, y, penalty = self.embed(concepts, responses, questions)
        self._penalty = penalty

        knowledge = self._encode(x, y)
        native = self.predict(torch.cat([knowledge, x], dim=-1)).squeeze(-1)  # (B, L)

        # AKT scores step t at position t; the shared contract scores step t+1.
        # Shifting here rather than shifting the inputs keeps the blocks above
        # identical to the paper and leaves one line to check. The last column
        # repeats the previous one to hold the (B, L) shape; it is never scored.
        shifted = torch.cat([native[:, 1:], native[:, -1:]], dim=1)
        return torch.sigmoid(shifted)
