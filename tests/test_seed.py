"""Tests for global seeding.

'Same seed, same result' is an acceptance criterion (docs/PLAN.md, task 2.5.3),
and it only holds if every generator is pinned -- not just torch's.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from src.utils.seed import DEFAULT_SEED, generator, seed_everything, seed_worker


def sample() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand()), float(torch.rand(1))


class TestSeedEverything:
    def test_the_same_seed_reproduces_every_generator(self) -> None:
        seed_everything(123)
        first = sample()
        seed_everything(123)
        assert sample() == first

    def test_a_different_seed_changes_the_draw(self) -> None:
        seed_everything(123)
        first = sample()
        seed_everything(124)
        assert sample() != first

    def test_python_random_is_covered_not_only_torch(self) -> None:
        """Data-order code often uses random.shuffle; missing it breaks reproducibility."""
        seed_everything(7)
        first = [random.random() for _ in range(5)]
        seed_everything(7)
        assert [random.random() for _ in range(5)] == first

    def test_returns_the_seed_for_logging(self) -> None:
        assert seed_everything(99) == 99

    def test_deterministic_mode_sets_the_cudnn_flags(self) -> None:
        seed_everything(1, deterministic=True)
        assert torch.backends.cudnn.deterministic
        assert not torch.backends.cudnn.benchmark
        # Restore the fast default so later tests are not slowed down.
        seed_everything(DEFAULT_SEED, deterministic=False)
        torch.use_deterministic_algorithms(False)

    def test_default_seed_matches_the_configs(self) -> None:
        assert DEFAULT_SEED == 42


class TestGenerator:
    def test_generators_with_the_same_seed_agree(self) -> None:
        assert torch.rand(3, generator=generator(5)).tolist() == (
            torch.rand(3, generator=generator(5)).tolist()
        )

    def test_generators_with_different_seeds_differ(self) -> None:
        assert torch.rand(3, generator=generator(5)).tolist() != (
            torch.rand(3, generator=generator(6)).tolist()
        )


class TestSeedWorker:
    def test_worker_seeding_is_derived_from_the_torch_seed(self) -> None:
        """num_workers > 0 otherwise reintroduces run-to-run variation silently."""
        torch.manual_seed(11)
        seed_worker(0)
        first = (random.random(), float(np.random.rand()))
        torch.manual_seed(11)
        seed_worker(0)
        assert (random.random(), float(np.random.rand())) == first
