"""Masked binary cross-entropy, plus hooks for model-specific penalties.

Padding is ~90% of a Junyi batch, so an unmasked BCE would optimise mostly for
predicting the padding value. :func:`masked_bce` therefore averages over valid
steps only, and normalises by the *number of valid steps* rather than by the
tensor size, so that a batch of short sequences and a batch of long ones
contribute comparable gradients.

AKT adds an L2 penalty on its Rasch difficulty parameters (Ghosh et al., 2020).
That term is declared by the model rather than hard-coded here, via
``BaseKTModel.regularisation()``, so the loss stays the same object for all
three models (docs/PLAN.md, task 2.1.4).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812  (the universal PyTorch spelling)

EPSILON = 1e-7
"""Clamp bound keeping ``log(p)`` finite when a model saturates."""


def masked_bce(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    from_logits: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    """Binary cross-entropy over valid time steps.

    Args:
        predictions: ``(B, L)`` probabilities, or logits when ``from_logits``.
        targets: ``(B, L)`` responses in ``{0, 1}``; values under padding are
            ignored, so callers need not sanitise them.
        mask: ``(B, L)`` bool, ``True`` on real interactions.
        from_logits: Use the numerically stable logit form. Preferred for models
            that expose pre-sigmoid outputs.
        reduction: ``"mean"`` (per valid step), ``"sum"``, or ``"none"``
            (per-step losses, zeroed under padding -- used by analyses that need
            per-interaction loss).

    Returns:
        A scalar, or ``(B, L)`` when ``reduction="none"``.

    Raises:
        ValueError: On shape mismatch or an unknown reduction.
    """
    if not predictions.shape == targets.shape == mask.shape:
        raise ValueError(
            f"shape mismatch: predictions {tuple(predictions.shape)}, "
            f"targets {tuple(targets.shape)}, mask {tuple(mask.shape)}"
        )
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")

    target = targets.to(predictions.dtype)
    if from_logits:
        per_step = F.binary_cross_entropy_with_logits(predictions, target, reduction="none")
    else:
        per_step = F.binary_cross_entropy(
            predictions.clamp(EPSILON, 1.0 - EPSILON), target, reduction="none"
        )

    per_step = per_step * mask.to(per_step.dtype)
    if reduction == "none":
        return per_step
    total = per_step.sum()
    if reduction == "sum":
        return total
    # Guard the empty-mask case: an all-padding batch must not produce NaN and
    # poison the optimiser state.
    valid = mask.sum().clamp(min=1).to(per_step.dtype)
    return total / valid


def shift_for_next_step(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align a model's outputs with the *next* interaction it must predict.

    Knowledge tracing predicts step ``t+1`` from steps ``1..t``, so a model whose
    output at position ``t`` describes step ``t+1`` must be compared against
    ``targets[1:]``. Doing this in one place stops the off-by-one from being
    re-derived (and eventually mis-derived) in each model.

    Returns:
        ``(predictions[:, :-1], targets[:, 1:], mask[:, :-1] & mask[:, 1:])`` --
        a step counts only when both it and its predecessor are real.
    """
    return (
        predictions[:, :-1],
        targets[:, 1:],
        mask[:, :-1] & mask[:, 1:],
    )
