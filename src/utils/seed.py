"""Global seeding for reproducible runs.

Reproducibility is a stated acceptance criterion (docs/PLAN.md, task 2.5.3:
same seed must give the same result, and three seeds are reported as
mean ± std). That only holds if *every* source of randomness is pinned, so
:func:`seed_everything` covers Python, NumPy and Torch rather than Torch alone.

The determinism knobs are separated from the seeds on purpose. cuDNN's
deterministic mode costs real throughput and, for some convolution and RNN
kernels, raises instead of silently falling back. Runs that feed the report
should set ``deterministic=True``; exploratory runs need not pay for it.
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED, *, deterministic: bool = False) -> int:
    """Seed Python, NumPy and Torch, and return the seed for logging.

    Args:
        seed: Value applied to every generator.
        deterministic: Also force deterministic cuDNN kernels and set the
            CUBLAS workspace variable that ``torch.use_deterministic_algorithms``
            requires. Slower, and some kernels have no deterministic
            implementation, so this stays opt-in.

    Returns:
        The seed, so callers can record it in ``meta.json`` without repeating it.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Must be set before the first CUBLAS handle is created, hence env var.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True

    logger.info("seeded everything with %s (deterministic=%s)", seed, deterministic)
    return seed


def seed_worker(worker_id: int) -> None:
    """Seed a DataLoader worker.

    Each worker inherits a distinct ``torch.initial_seed()`` derived from the
    base seed; deriving Python and NumPy seeds from it keeps workers different
    from each other but identical across runs. Without this, ``num_workers > 0``
    quietly reintroduces run-to-run variation.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def generator(seed: int = DEFAULT_SEED) -> torch.Generator:
    """A seeded generator for DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen
