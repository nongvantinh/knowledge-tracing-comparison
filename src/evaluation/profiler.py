"""Computational-cost measurement: seconds per epoch, peak GPU memory, parameters.

The comparison in Chapter 4 is not only about AUC. GKT costs ``O(C^2)`` in the
number of concepts, which on Junyi's 722 concepts is a different order of
magnitude from DKT -- a model that wins by 0.005 AUC while costing ten times the
memory is a different recommendation (docs/PLAN.md, task 2.1.6).

Peak memory is read from ``torch.cuda.max_memory_allocated`` and reset per
measurement, so a later epoch does not inherit an earlier one's high-water mark.
"""

from __future__ import annotations

import logging
import time
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from types import TracebackType

import torch

logger = logging.getLogger(__name__)


@dataclass
class Profile:
    """Cost of one measured region."""

    seconds: float
    peak_memory_mib: float
    device: str

    def to_dict(self) -> dict[str, float | str]:
        return {
            "seconds": round(self.seconds, 4),
            "peak_memory_mib": round(self.peak_memory_mib, 2),
            "device": self.device,
        }


# Lowercase on purpose: it reads as a statement at the call site
# (`with profile_region(...)`), the same convention the standard library uses for
# contextlib.suppress and torch uses for torch.no_grad.
class profile_region(AbstractContextManager["profile_region"]):  # noqa: N801
    """Time a block and record its peak CUDA allocation.

    Usage::

        with profile_region("epoch", device) as region:
            train_one_epoch(...)
        print(region.result.seconds)

    On CPU the memory figure is ``0.0`` rather than an error: the profiler must
    not be the reason a laptop run fails.
    """

    def __init__(self, name: str, device: torch.device | str = "cpu") -> None:
        self.name = name
        self.device = torch.device(device)
        self.result: Profile | None = None
        self._start = 0.0

    @property
    def _on_cuda(self) -> bool:
        return self.device.type == "cuda" and torch.cuda.is_available()

    def __enter__(self) -> profile_region:
        if self._on_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._on_cuda:
            # Kernels are asynchronous: without this the timing measures how long
            # it took to *queue* the work, not to do it.
            torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - self._start
        peak = torch.cuda.max_memory_allocated(self.device) / 1024**2 if self._on_cuda else 0.0
        self.result = Profile(seconds=seconds, peak_memory_mib=peak, device=str(self.device))
        logger.debug("%s: %.3fs, peak %.1f MiB", self.name, seconds, peak)


@dataclass
class RunProfile:
    """Cost accumulated across a whole training run."""

    epoch_seconds: list[float] = field(default_factory=list)
    peak_memory_mib: float = 0.0
    n_parameters: int = 0
    device: str = "cpu"

    def record(self, profile: Profile) -> None:
        self.epoch_seconds.append(profile.seconds)
        self.peak_memory_mib = max(self.peak_memory_mib, profile.peak_memory_mib)
        self.device = profile.device

    @property
    def seconds_per_epoch(self) -> float:
        """Mean epoch time. The headline cost number in the report."""
        if not self.epoch_seconds:
            return float("nan")
        return sum(self.epoch_seconds) / len(self.epoch_seconds)

    @property
    def total_seconds(self) -> float:
        return sum(self.epoch_seconds)

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "n_epochs": len(self.epoch_seconds),
            "seconds_per_epoch": round(self.seconds_per_epoch, 3),
            "total_seconds": round(self.total_seconds, 2),
            "peak_memory_mib": round(self.peak_memory_mib, 2),
            "n_parameters": self.n_parameters,
            "device": self.device,
        }


def count_parameters(model: torch.nn.Module, *, trainable_only: bool = True) -> int:
    """Parameter count, matching what the report tabulates."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad or not trainable_only
    )
