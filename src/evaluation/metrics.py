"""Prediction metrics computed only on valid (non-padded) time steps.

Two properties of these benchmarks decide how the numbers must be reported, and
both are visible in ``docs/notes/dataset_comparison.md``:

* **Padding dominates.** A learner with 20 interactions still occupies a
  200-wide row, so 90% of that row is padding. Averaging over the padded tensor
  would report the model's skill at predicting zeros.
* **Label balance spans 0.37 to 0.83.** On Junyi, always answering "correct"
  scores ACC = 0.8288 while learning nothing. Accuracy alone is therefore not
  interpretable across datasets, which is why :func:`compute_metrics` always
  returns ``majority_baseline`` next to ``acc`` -- the comparison is meaningless
  without it, so the two travel together.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

METRIC_NAMES = ("auc", "acc", "rmse", "majority_baseline", "n_interactions", "positive_rate")


@dataclass(frozen=True)
class Metrics:
    """Metrics for one split, all computed on the same masked selection."""

    auc: float
    acc: float
    rmse: float
    majority_baseline: float
    positive_rate: float
    n_interactions: int

    @property
    def lift_over_baseline(self) -> float:
        """ACC minus the majority-class ACC. Negative means worse than guessing."""
        return self.acc - self.majority_baseline

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"auc={self.auc:.4f} acc={self.acc:.4f} "
            f"(baseline {self.majority_baseline:.4f}, "
            f"{self.lift_over_baseline:+.4f}) rmse={self.rmse:.4f} "
            f"n={self.n_interactions:,}"
        )


def flatten(
    predictions: torch.Tensor | np.ndarray,
    targets: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Select and flatten the valid steps of a ``(B, L)`` prediction tensor.

    Args:
        predictions: Probabilities in ``[0, 1]``.
        targets: Ground-truth responses in ``{0, 1}``.
        mask: ``True`` where the step is a real interaction.

    Returns:
        ``(y_pred, y_true)`` as 1-D float64 / int arrays over valid steps only.

    Raises:
        ValueError: If the three arrays disagree in shape.
    """
    pred = _to_numpy(predictions)
    true = _to_numpy(targets)
    keep = _to_numpy(mask).astype(bool)
    if not pred.shape == true.shape == keep.shape:
        raise ValueError(
            f"shape mismatch: predictions {pred.shape}, targets {true.shape}, mask {keep.shape}"
        )
    return pred[keep].astype(np.float64), true[keep].astype(np.int64)


def _to_numpy(value: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def compute_metrics(
    predictions: torch.Tensor | np.ndarray,
    targets: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray,
    *,
    threshold: float = 0.5,
) -> Metrics:
    """Compute AUC, ACC, RMSE and the majority-class baseline on valid steps.

    ``auc`` is ``nan`` when the selection contains a single class -- which
    happens on tiny validation folds and in smoke tests. Returning ``nan``
    rather than raising lets a run continue and makes the gap visible in the
    logs, but early stopping must then treat ``nan`` as "no improvement"
    (see :class:`src.training.trainer.EarlyStopping`).
    """
    y_pred, y_true = flatten(predictions, targets, mask)
    if y_true.size == 0:
        return Metrics(
            auc=float("nan"),
            acc=float("nan"),
            rmse=float("nan"),
            majority_baseline=float("nan"),
            positive_rate=float("nan"),
            n_interactions=0,
        )

    positive_rate = float(y_true.mean())
    n_classes = np.unique(y_true).size
    if n_classes < 2:
        logger.warning(
            "AUC undefined: all %s valid targets belong to one class (positive_rate=%.4f)",
            y_true.size,
            positive_rate,
        )
        auc = float("nan")
    else:
        auc = float(roc_auc_score(y_true, y_pred))

    return Metrics(
        auc=auc,
        acc=float(((y_pred >= threshold).astype(np.int64) == y_true).mean()),
        rmse=float(np.sqrt(np.mean((y_pred - y_true) ** 2))),
        majority_baseline=float(max(positive_rate, 1.0 - positive_rate)),
        positive_rate=positive_rate,
        n_interactions=int(y_true.size),
    )


def accuracy_by_position(
    predictions: torch.Tensor | np.ndarray,
    targets: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray,
    *,
    bands: tuple[tuple[str, int, int], ...] = (
        ("early", 0, 20),
        ("mid", 20, 100),
        ("late", 100, 200),
    ),
) -> dict[str, Metrics]:
    """Metrics split by position within the sequence -- the core of RQ1.

    DKT is expected to degrade at late positions while AKT holds; that claim is
    only testable if the metrics are sliced by position rather than pooled.
    """
    pred = _to_numpy(predictions)
    true = _to_numpy(targets)
    keep = _to_numpy(mask).astype(bool)

    result: dict[str, Metrics] = {}
    for name, start, stop in bands:
        end = min(stop, pred.shape[1])
        if start >= end:
            continue
        band = np.zeros_like(keep)
        band[:, start:end] = True
        result[name] = compute_metrics(pred, true, keep & band)
    return result
