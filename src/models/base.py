"""The contract every knowledge-tracing model implements.

The trainer must not know whether it is running DKT, GKT or AKT: that is what
makes the comparison in Chapter 4 fair, since all three then see the same batch
order, the same loss, the same early-stopping rule and the same metrics. This
module states the one interface that buys that (docs/PLAN.md, task 2.1.1).

Concrete models are added in Phase 2 weeks 5-7; nothing here implements one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn


class BaseKTModel(nn.Module, ABC):
    """Abstract base for DKT, GKT and AKT.

    A subclass promises three things:

    1. :meth:`forward` returns ``(B, L)`` **probabilities** aligned so that
       position ``t`` predicts the response at step ``t+1``. Alignment is fixed
       here rather than per model so the shared loss can apply
       :func:`~src.training.loss.shift_for_next_step` once.
    2. It reads only ``concepts``, ``responses`` and the optional ``questions``
       and ``mask``. A model needing more (GKT needs a graph, AKT needs question
       ids) takes it in ``__init__``, not in ``forward``.
    3. It never looks at step ``t+1`` or later when predicting step ``t+1``.
       :meth:`assert_causal` is the shared test of that promise.

    Args:
        n_concepts: Concept vocabulary size **including** the padding slot.
        n_questions: Question vocabulary size including padding, or ``None`` for
            concept-only operation.
    """

    #: Whether the model can use question-level ids. AKT's Rasch embedding needs
    #: them; DKT and GKT ignore them entirely.
    uses_questions: bool = False

    #: Whether the model needs a concept graph. Declared here so the training
    #: script can refuse a config that forgot one, rather than let the model
    #: fall back to an edgeless graph and quietly report per-concept DKT
    #: numbers under a GKT heading.
    needs_graph: bool = False

    def __init__(self, n_concepts: int, n_questions: int | None = None) -> None:
        super().__init__()
        if n_concepts < 2:
            raise ValueError(
                f"n_concepts={n_concepts} is too small; the value must include the "
                "padding slot, so the minimum meaningful size is 2"
            )
        self.n_concepts = n_concepts
        self.n_questions = n_questions

    @abstractmethod
    def forward(
        self,
        concepts: torch.Tensor,
        responses: torch.Tensor,
        questions: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict the probability of a correct answer at each next step.

        Args:
            concepts: ``(B, L)`` int64 concept indices, 0 = padding.
            responses: ``(B, L)`` int64 responses in ``{0, 1}``.
            questions: ``(B, L)`` int64 question indices, or ``None``.
            mask: ``(B, L)`` bool, ``True`` on real interactions.

        Returns:
            ``(B, L)`` float probabilities in ``[0, 1]``.
        """

    def regularisation(self) -> torch.Tensor:
        """Model-specific penalty added to the loss. Zero unless overridden.

        AKT overrides this with the L2 term on its difficulty parameters, which
        keeps that model's quirk out of the shared training loop.
        """
        return torch.zeros((), device=self.device)

    # -- introspection used by the profiler and the report --------------------

    @property
    def device(self) -> torch.device:
        """Device of the first parameter; models here are never sharded."""
        return next(self.parameters()).device

    def count_parameters(self, *, trainable_only: bool = True) -> int:
        """Number of parameters, for the computational-cost table."""
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad or not trainable_only
        )

    def describe(self) -> dict[str, Any]:
        return {
            "model": type(self).__name__.lower(),
            "n_concepts": self.n_concepts,
            "n_questions": self.n_questions,
            "uses_questions": self.uses_questions,
            "n_parameters": self.count_parameters(),
        }

    # -- shared correctness check --------------------------------------------

    @torch.no_grad()
    def assert_causal(self, batch_size: int = 2, seq_len: int = 8) -> None:
        """Verify that no output depends on a future input.

        Perturbs the input at the last position and requires every earlier
        output to be unchanged. Every model must pass this: a model that leaks
        the future scores extremely well and is worthless, and the failure is
        invisible in the loss curve.

        Raises:
            AssertionError: If an earlier prediction moved.
        """
        was_training = self.training
        self.eval()
        try:
            device = self.device
            generator = torch.Generator(device="cpu").manual_seed(0)
            concepts = torch.randint(
                1, self.n_concepts, (batch_size, seq_len), generator=generator
            ).to(device)
            responses = torch.randint(0, 2, (batch_size, seq_len), generator=generator).to(device)
            questions = (
                torch.randint(1, self.n_questions, (batch_size, seq_len), generator=generator).to(
                    device
                )
                if self.uses_questions and self.n_questions
                else None
            )
            mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)

            before = self(concepts, responses, questions, mask)
            altered = responses.clone()
            altered[:, -1] = 1 - altered[:, -1]
            after = self(concepts, altered, questions, mask)

            drift = (before[:, :-1] - after[:, :-1]).abs().max().item()
            if drift > 1e-5:
                raise AssertionError(
                    f"{type(self).__name__} leaks the future: changing the response at the "
                    f"last step moved an earlier prediction by {drift:.2e}"
                )
        finally:
            self.train(was_training)
