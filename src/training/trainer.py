"""The shared epoch loop: train, validate, stop early, checkpoint, resume.

Every model runs through this one loop, which is what makes Chapter 4's
comparison a comparison of models rather than of training setups. Three
decisions are worth stating because they change results:

* **Early stopping watches validation AUC, not loss.** Label balance runs from
  0.37 to 0.83 across the four benchmarks, so loss and AUC do not peak at the
  same epoch; AUC is what the report compares, so AUC is what selects the epoch.
* **The best checkpoint is the one restored.** Training continues for
  ``patience`` epochs past the peak; evaluating the final weights instead of the
  best ones would report a model nobody chose.
* **Resume is exact, not approximate.** A checkpoint carries optimizer and
  early-stopping state alongside the weights, because a run interrupted at epoch
  40 and resumed must land where the uninterrupted run would have
  (docs/PLAN.md, task 2.1.3).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data.dataset import KTBatch
from src.evaluation.metrics import Metrics, compute_metrics
from src.evaluation.profiler import RunProfile, count_parameters, profile_region
from src.models.base import BaseKTModel
from src.training.loss import masked_bce, shift_for_next_step

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------


@dataclass
class EarlyStopping:
    """Stop when the monitored metric has not improved for ``patience`` epochs.

    ``nan`` counts as "no improvement" rather than raising: a validation fold
    with a single class yields ``nan`` AUC, and a smoke test should not crash on
    that. It cannot silently win either, since ``nan`` fails every comparison.
    """

    patience: int = 10
    mode: str = "max"
    min_delta: float = 0.0
    best: float = field(init=False)
    best_epoch: int = field(default=-1, init=False)
    epochs_without_improvement: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got {self.mode!r}")
        self.best = -math.inf if self.mode == "max" else math.inf

    def is_improvement(self, value: float) -> bool:
        if math.isnan(value):
            return False
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def update(self, value: float, epoch: int) -> bool:
        """Record an epoch's metric. Returns ``True`` if it is a new best."""
        if self.is_improvement(value):
            self.best = value
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
            return True
        self.epochs_without_improvement += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience

    def state_dict(self) -> dict[str, Any]:
        return {
            "patience": self.patience,
            "mode": self.mode,
            "min_delta": self.min_delta,
            "best": self.best,
            "best_epoch": self.best_epoch,
            "epochs_without_improvement": self.epochs_without_improvement,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best = state["best"]
        self.best_epoch = state["best_epoch"]
        self.epochs_without_improvement = state["epochs_without_improvement"]


# ---------------------------------------------------------------------------
# Configuration and history
# ---------------------------------------------------------------------------


@dataclass
class TrainerConfig:
    """Training knobs, mirroring the ``train`` section of a YAML config."""

    epochs: int = 200
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 10.0
    optimizer: str = "adam"
    patience: int = 10
    monitor: str = "valid_auc"
    mode: str = "max"
    device: str = "cuda"
    amp: bool = False
    log_every: int = 0
    progress: bool = True

    @classmethod
    def from_config(cls, config: Any) -> TrainerConfig:
        """Build from a :class:`~src.utils.config.Config`."""
        train = config.section("train")
        stopping = train.get("early_stopping", {})
        return cls(
            epochs=int(train.get("epochs", 200)),
            learning_rate=float(train.get("learning_rate", 1e-3)),
            weight_decay=float(train.get("weight_decay", 0.0)),
            grad_clip=float(train.get("grad_clip", 10.0)),
            optimizer=str(train.get("optimizer", "adam")),
            patience=int(stopping.get("patience", 10)),
            monitor=str(stopping.get("monitor", "valid_auc")),
            mode=str(stopping.get("mode", "max")),
            device=str(train.get("device", "cuda")),
            amp=bool(train.get("amp", False)),
            log_every=int(train.get("log_every", 0)),
        )

    def resolved_device(self) -> torch.device:
        """Fall back to CPU with a warning rather than crashing on a CPU-only box."""
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("device=%s requested but CUDA is unavailable; using CPU", self.device)
            return torch.device("cpu")
        return torch.device(self.device)


@dataclass
class EpochRecord:
    """One row of the training history."""

    epoch: int
    train_loss: float
    valid_loss: float
    valid_auc: float
    valid_acc: float
    valid_rmse: float
    seconds: float
    is_best: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


@dataclass
class TrainingResult:
    """Everything a completed run produced."""

    run_name: str
    best_epoch: int
    best_score: float
    history: list[EpochRecord]
    valid_metrics: Metrics
    test_metrics: Metrics | None
    profile: RunProfile
    stopped_early: bool
    model: dict[str, Any] = field(default_factory=dict)
    """``BaseKTModel.describe()`` of the model that produced this run.

    Stored because some of it is not recoverable from the config: GKT's
    ``isolated_concepts`` and ``graph_density`` come from the adjacency tensor
    actually trained on, and every RQ2 table has to print the first of them
    beside the AUC. Reading it back out of the result file is the only way the
    report cannot disagree with the run.
    """

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "stopped_early": self.stopped_early,
            "model": self.model,
            "valid": self.valid_metrics.to_dict(),
            "test": self.test_metrics.to_dict() if self.test_metrics else None,
            "profile": self.profile.to_dict(),
            "history": [record.to_dict() for record in self.history],
        }


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """Model-agnostic training loop.

    Args:
        model: Any :class:`~src.models.base.BaseKTModel`.
        config: Training knobs.
        output_dir: Where ``best.pt``, ``last.pt``, ``history.json`` and
            ``metrics.json`` are written.
        run_name: Identifier used in logs and TensorBoard.
        writer: Optional ``SummaryWriter``. Kept as a parameter rather than
            constructed here so tests need no TensorBoard on disk.
    """

    def __init__(
        self,
        model: BaseKTModel,
        config: TrainerConfig,
        *,
        output_dir: Path,
        run_name: str = "run",
        writer: Any | None = None,
    ) -> None:
        self.config = config
        self.device = config.resolved_device()
        self.model = model.to(self.device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.writer = writer

        self.optimizer = self._build_optimizer()
        self.stopper = EarlyStopping(patience=config.patience, mode=config.mode, min_delta=0.0)
        self.profile = RunProfile(n_parameters=count_parameters(model), device=str(self.device))
        self.history: list[EpochRecord] = []
        self.start_epoch = 0

    def _build_optimizer(self) -> torch.optim.Optimizer:
        name = self.config.optimizer.lower()
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        lr, decay = self.config.learning_rate, self.config.weight_decay
        if name == "adam":
            return torch.optim.Adam(parameters, lr=lr, weight_decay=decay)
        if name == "adamw":
            return torch.optim.AdamW(parameters, lr=lr, weight_decay=decay)
        if name == "sgd":
            return torch.optim.SGD(parameters, lr=lr, weight_decay=decay, momentum=0.9)
        raise ValueError(f"Unknown optimizer {self.config.optimizer!r}: use adam, adamw or sgd")

    # -- one pass ------------------------------------------------------------

    def _forward(self, batch: KTBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the model and align outputs with the next-step targets."""
        predictions = self.model(
            batch.concepts,
            batch.responses,
            batch.questions if self.model.uses_questions else None,
            batch.mask,
        )
        return shift_for_next_step(predictions, batch.responses, batch.mask)

    def train_epoch(self, loader: DataLoader[KTBatch], epoch: int) -> float:
        """One optimisation pass. Returns mean loss per valid interaction."""
        self.model.train()
        total_loss = 0.0
        total_steps = 0

        iterator: Any = loader
        if self.config.progress:
            iterator = tqdm(loader, desc=f"epoch {epoch}", leave=False, dynamic_ncols=True)

        for step, raw in enumerate(iterator):
            batch = raw.to(self.device)
            predictions, targets, mask = self._forward(batch)

            loss = masked_bce(predictions, targets, mask) + self.model.regularisation()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.config.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()

            valid = int(mask.sum())
            total_loss += float(loss.item()) * valid
            total_steps += valid
            if self.config.log_every and step % self.config.log_every == 0:
                logger.debug("epoch %s step %s loss %.5f", epoch, step, loss.item())

        return total_loss / max(total_steps, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader[KTBatch]) -> tuple[Metrics, float]:
        """Metrics and mean loss on a split, computed on valid steps only."""
        self.model.eval()
        predictions: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        total_loss = 0.0
        total_steps = 0

        for raw in loader:
            batch = raw.to(self.device)
            pred, target, mask = self._forward(batch)
            total_loss += float(masked_bce(pred, target, mask, reduction="sum").item())
            total_steps += int(mask.sum())
            predictions.append(pred.detach().cpu())
            targets.append(target.detach().cpu())
            masks.append(mask.detach().cpu())

        if not predictions:
            raise ValueError("cannot evaluate an empty loader")

        metrics = compute_metrics(torch.cat(predictions), torch.cat(targets), torch.cat(masks))
        return metrics, total_loss / max(total_steps, 1)

    # -- the loop ------------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader[KTBatch],
        valid_loader: DataLoader[KTBatch],
        *,
        test_loader: DataLoader[KTBatch] | None = None,
    ) -> TrainingResult:
        """Train to convergence, restore the best weights, then score.

        The test split is touched exactly once, after early stopping has chosen
        an epoch on validation data. Scoring it per epoch would make it a second
        validation set and the reported number meaningless.
        """
        logger.info(
            "training %s on %s for up to %s epochs (patience %s on %s)",
            self.run_name,
            self.device,
            self.config.epochs,
            self.config.patience,
            self.config.monitor,
        )

        stopped_early = False
        for epoch in range(self.start_epoch, self.config.epochs):
            with profile_region(f"epoch{epoch}", self.device) as region:
                train_loss = self.train_epoch(train_loader, epoch)
                metrics, valid_loss = self.evaluate(valid_loader)
            assert region.result is not None
            self.profile.record(region.result)

            score = self._score(metrics, valid_loss)
            is_best = self.stopper.update(score, epoch)
            record = EpochRecord(
                epoch=epoch,
                train_loss=train_loss,
                valid_loss=valid_loss,
                valid_auc=metrics.auc,
                valid_acc=metrics.acc,
                valid_rmse=metrics.rmse,
                seconds=region.result.seconds,
                is_best=is_best,
            )
            self.history.append(record)
            self._log_epoch(record, metrics)

            self.save_checkpoint("last.pt", epoch)
            if is_best:
                self.save_checkpoint("best.pt", epoch)

            if self.stopper.should_stop:
                logger.info(
                    "early stop at epoch %s: no improvement in %s epochs (best %.4f @ epoch %s)",
                    epoch,
                    self.config.patience,
                    self.stopper.best,
                    self.stopper.best_epoch,
                )
                stopped_early = True
                break

        self.load_checkpoint(self.output_dir / "best.pt", weights_only_restore=True)
        valid_metrics, _ = self.evaluate(valid_loader)
        test_metrics = self.evaluate(test_loader)[0] if test_loader is not None else None

        result = TrainingResult(
            run_name=self.run_name,
            best_epoch=self.stopper.best_epoch,
            best_score=self.stopper.best,
            history=self.history,
            valid_metrics=valid_metrics,
            test_metrics=test_metrics,
            profile=self.profile,
            stopped_early=stopped_early,
            model=self.model.describe(),
        )
        self._write_results(result)
        return result

    def _score(self, metrics: Metrics, valid_loss: float) -> float:
        """Value the early-stopping rule watches."""
        lookup = {
            "valid_auc": metrics.auc,
            "valid_acc": metrics.acc,
            "valid_rmse": metrics.rmse,
            "valid_loss": valid_loss,
        }
        if self.config.monitor not in lookup:
            raise ValueError(
                f"Unknown monitor {self.config.monitor!r}; choose one of {sorted(lookup)}"
            )
        return lookup[self.config.monitor]

    def _log_epoch(self, record: EpochRecord, metrics: Metrics) -> None:
        logger.info(
            "epoch %3d | train %.5f | valid %.5f | %s%s",
            record.epoch,
            record.train_loss,
            record.valid_loss,
            metrics,
            "  *best" if record.is_best else "",
        )
        if self.writer is not None:
            self.writer.add_scalar("loss/train", record.train_loss, record.epoch)
            self.writer.add_scalar("loss/valid", record.valid_loss, record.epoch)
            self.writer.add_scalar("valid/auc", record.valid_auc, record.epoch)
            self.writer.add_scalar("valid/acc", record.valid_acc, record.epoch)
            self.writer.add_scalar("valid/rmse", record.valid_rmse, record.epoch)

    # -- persistence ---------------------------------------------------------

    def save_checkpoint(self, name: str, epoch: int) -> Path:
        """Write weights, optimizer and stopping state so a resume is exact."""
        path = self.output_dir / name
        torch.save(
            {
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "early_stopping": self.stopper.state_dict(),
                "history": [record.to_dict() for record in self.history],
                "run_name": self.run_name,
            },
            path,
        )
        return path

    def load_checkpoint(self, path: Path, *, weights_only_restore: bool = False) -> int:
        """Restore a checkpoint. Returns the epoch it was written at.

        Args:
            path: Checkpoint file. A missing file is not an error when
                ``weights_only_restore`` is set -- a run that stopped before its
                first validation has no best checkpoint, and its final weights
                are then the right thing to keep.
            weights_only_restore: Load weights but not optimizer or stopping
                state. Used after ``fit`` to restore the best epoch.
        """
        path = Path(path)
        if not path.exists():
            if weights_only_restore:
                logger.warning("no checkpoint at %s; keeping the current weights", path)
                return -1
            raise FileNotFoundError(f"checkpoint not found: {path}")

        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state"])
        if weights_only_restore:
            logger.info("restored best weights from epoch %s", payload["epoch"])
            return int(payload["epoch"])

        self.optimizer.load_state_dict(payload["optimizer_state"])
        self.stopper.load_state_dict(payload["early_stopping"])
        self.history = [EpochRecord(**row) for row in payload.get("history", [])]
        self.start_epoch = int(payload["epoch"]) + 1
        logger.info("resumed %s from epoch %s", path.name, payload["epoch"])
        return int(payload["epoch"])

    def _write_results(self, result: TrainingResult) -> None:
        (self.output_dir / "metrics.json").write_text(
            json.dumps(result.to_dict(), indent=2), encoding="utf-8"
        )
        logger.info(
            "%s done: best %s=%.4f @ epoch %s | valid %s%s",
            self.run_name,
            self.config.monitor,
            result.best_score,
            result.best_epoch,
            result.valid_metrics,
            f" | test {result.test_metrics}" if result.test_metrics else "",
        )
