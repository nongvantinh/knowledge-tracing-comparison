"""Tests for the shared training loop, registry and model contract.

The loop is exercised end to end with a deliberately tiny model defined here.
It is *not* DKT and is not registered under a real name: the point is to prove
the harness works before any of the three papers is implemented, so that when a
model later scores badly the loop is not a suspect.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from src.data.dataset import KTSequenceDataset, build_loader
from src.evaluation.profiler import RunProfile, count_parameters, profile_region
from src.models.base import BaseKTModel
from src.models.registry import (
    _REGISTRY,
    available,
    build_model,
    get_model_class,
    register,
)
from src.training.trainer import EarlyStopping, Trainer, TrainerConfig
from tests.test_dataset import make_processed


class TinyKT(BaseKTModel):
    """A one-layer GRU over (concept, response) pairs. A stand-in, not a baseline."""

    uses_questions = False

    def __init__(
        self, n_concepts: int, n_questions: int | None = None, hidden_size: int = 8
    ) -> None:
        super().__init__(n_concepts, n_questions)
        self.embedding = nn.Embedding(2 * n_concepts, hidden_size, padding_idx=0)
        self.rnn = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, concepts, responses, questions=None, mask=None):
        interaction = concepts + responses * self.n_concepts
        hidden, _ = self.rnn(self.embedding(interaction))
        return torch.sigmoid(self.head(hidden)).squeeze(-1)


@pytest.fixture
def loaders(tmp_path: Path):
    processed = make_processed(tmp_path / "synthetic", n_learners=12, seqs_per_learner=2)
    dataset = KTSequenceDataset(processed)
    train = build_loader(dataset, batch_size=4, shuffle=True, seed=42)
    valid = build_loader(dataset, batch_size=4)
    return train, valid


@pytest.fixture
def config() -> TrainerConfig:
    return TrainerConfig(epochs=2, patience=5, device="cpu", progress=False, learning_rate=1e-2)


class TestEarlyStopping:
    def test_improvement_resets_the_counter(self) -> None:
        stopper = EarlyStopping(patience=2, mode="max")
        stopper.update(0.70, 0)
        stopper.update(0.69, 1)
        assert stopper.epochs_without_improvement == 1
        stopper.update(0.75, 2)
        assert stopper.epochs_without_improvement == 0
        assert stopper.best_epoch == 2

    def test_stops_after_patience_epochs_without_improvement(self) -> None:
        stopper = EarlyStopping(patience=2, mode="max")
        stopper.update(0.70, 0)
        stopper.update(0.69, 1)
        assert not stopper.should_stop
        stopper.update(0.68, 2)
        assert stopper.should_stop

    def test_min_mode_prefers_smaller_values(self) -> None:
        stopper = EarlyStopping(patience=2, mode="min")
        stopper.update(0.5, 0)
        assert stopper.update(0.4, 1)
        assert not stopper.update(0.6, 2)

    def test_nan_never_counts_as_an_improvement(self) -> None:
        """A single-class validation fold yields nan AUC; it must not win."""
        stopper = EarlyStopping(patience=2, mode="max")
        stopper.update(0.70, 0)
        assert not stopper.update(float("nan"), 1)
        assert stopper.best == pytest.approx(0.70)
        assert stopper.best_epoch == 0

    def test_state_round_trips_so_a_resume_is_exact(self) -> None:
        stopper = EarlyStopping(patience=3, mode="max")
        stopper.update(0.8, 4)
        stopper.update(0.7, 5)
        restored = EarlyStopping(patience=3, mode="max")
        restored.load_state_dict(stopper.state_dict())
        assert restored.best == stopper.best
        assert restored.best_epoch == stopper.best_epoch
        assert restored.epochs_without_improvement == stopper.epochs_without_improvement

    def test_rejects_an_unknown_mode(self) -> None:
        with pytest.raises(ValueError, match="max"):
            EarlyStopping(mode="sideways")


class TestBaseContract:
    def test_causality_check_passes_for_a_causal_model(self) -> None:
        TinyKT(n_concepts=5).assert_causal()

    def test_causality_check_catches_a_model_that_sees_the_future(self) -> None:
        """A leaking model scores beautifully and is worthless; the loss never shows it."""

        class Leaky(TinyKT):
            def forward(self, concepts, responses, questions=None, mask=None):
                # Reverse time, so position t is computed from later steps.
                flipped = super().forward(concepts.flip(1), responses.flip(1))
                return flipped.flip(1)

        with pytest.raises(AssertionError, match="leaks the future"):
            Leaky(n_concepts=5).assert_causal()

    def test_regularisation_defaults_to_zero(self) -> None:
        assert TinyKT(n_concepts=5).regularisation().item() == 0.0

    def test_vocabulary_size_must_include_the_padding_slot(self) -> None:
        with pytest.raises(ValueError, match="padding slot"):
            TinyKT(n_concepts=1)

    def test_describe_reports_the_parameter_count(self) -> None:
        model = TinyKT(n_concepts=5)
        assert model.describe()["n_parameters"] == count_parameters(model)


class TestRegistry:
    def test_round_trip_through_the_registry(self) -> None:
        name = "_tiny_test_model"
        register(name)(TinyKT)
        try:
            assert name in available()
            assert get_model_class(name) is TinyKT
            model = build_model(name, n_concepts=5, hidden_size=4)
            assert isinstance(model, TinyKT)
        finally:
            _REGISTRY.pop(name, None)

    def test_unknown_name_lists_what_is_registered(self) -> None:
        with pytest.raises(KeyError, match="Registered models"):
            get_model_class("nope")

    def test_registering_a_name_twice_is_refused(self) -> None:
        """Silent replacement would make the winner depend on import order."""
        name = "_dup_test_model"
        register(name)(TinyKT)
        try:
            with pytest.raises(ValueError, match="already registered"):
                register(name)(type("Other", (TinyKT,), {}))
        finally:
            _REGISTRY.pop(name, None)


class TestTrainer:
    def test_fit_runs_and_writes_its_artefacts(self, loaders, config, tmp_path) -> None:
        train, valid = loaders
        trainer = Trainer(TinyKT(n_concepts=4), config, output_dir=tmp_path / "run")
        result = trainer.fit(train, valid)

        assert len(result.history) == config.epochs
        assert (tmp_path / "run" / "best.pt").exists()
        assert (tmp_path / "run" / "last.pt").exists()
        payload = json.loads((tmp_path / "run" / "metrics.json").read_text(encoding="utf-8"))
        assert payload["valid"]["n_interactions"] > 0

    def test_the_model_learns_something_on_a_learnable_signal(self, tmp_path) -> None:
        """A loop that cannot reduce loss on a trivial task is broken, not unlucky."""
        processed = make_processed(tmp_path / "synthetic", n_learners=12)
        dataset = KTSequenceDataset(processed)
        loader = build_loader(dataset, batch_size=4, shuffle=True, seed=0)
        config = TrainerConfig(
            epochs=6, patience=99, device="cpu", progress=False, learning_rate=5e-2
        )
        trainer = Trainer(TinyKT(n_concepts=4, hidden_size=16), config, output_dir=tmp_path / "run")
        result = trainer.fit(loader, loader)
        assert result.history[-1].train_loss < result.history[0].train_loss

    def test_test_split_is_scored_only_when_asked(self, loaders, config, tmp_path) -> None:
        """Scoring it per epoch would turn it into a second validation set."""
        train, valid = loaders
        without = Trainer(TinyKT(n_concepts=4), config, output_dir=tmp_path / "a").fit(train, valid)
        assert without.test_metrics is None
        with_test = Trainer(TinyKT(n_concepts=4), config, output_dir=tmp_path / "b").fit(
            train, valid, test_loader=valid
        )
        assert with_test.test_metrics is not None

    def test_early_stopping_ends_the_run(self, loaders, tmp_path, monkeypatch) -> None:
        """Pin the monitored score so the stop is deterministic rather than data-dependent.

        A constant score improves once (from -inf at epoch 0) and never again,
        so the run must end after `patience` further epochs -- epoch 2 here.
        """
        train, valid = loaders
        config = TrainerConfig(epochs=50, patience=1, device="cpu", progress=False)
        trainer = Trainer(TinyKT(n_concepts=4), config, output_dir=tmp_path / "run")
        monkeypatch.setattr(Trainer, "_score", lambda self, metrics, loss: 0.5)

        result = trainer.fit(train, valid)
        assert result.stopped_early
        assert len(result.history) == 2
        assert result.best_epoch == 0

    def test_resume_restores_epoch_and_stopping_state(self, loaders, config, tmp_path) -> None:
        train, valid = loaders
        first = Trainer(TinyKT(n_concepts=4), config, output_dir=tmp_path / "run")
        first.fit(train, valid)

        second = Trainer(TinyKT(n_concepts=4), config, output_dir=tmp_path / "run")
        second.load_checkpoint(tmp_path / "run" / "last.pt")
        assert second.start_epoch == config.epochs
        assert len(second.history) == config.epochs

    def test_missing_checkpoint_is_an_error_unless_restoring_weights(
        self, config, tmp_path
    ) -> None:
        trainer = Trainer(TinyKT(n_concepts=4), config, output_dir=tmp_path / "run")
        with pytest.raises(FileNotFoundError):
            trainer.load_checkpoint(tmp_path / "nope.pt")
        assert trainer.load_checkpoint(tmp_path / "nope.pt", weights_only_restore=True) == -1

    def test_unknown_monitor_is_reported(self, loaders, tmp_path) -> None:
        train, valid = loaders
        config = TrainerConfig(epochs=1, device="cpu", progress=False, monitor="valid_f1")
        with pytest.raises(ValueError, match="Unknown monitor"):
            Trainer(TinyKT(n_concepts=4), config, output_dir=tmp_path / "run").fit(train, valid)

    def test_unknown_optimizer_is_reported(self, config, tmp_path) -> None:
        config.optimizer = "rmsprop"
        with pytest.raises(ValueError, match="Unknown optimizer"):
            Trainer(TinyKT(n_concepts=4), config, output_dir=tmp_path / "run")

    def test_cuda_request_falls_back_to_cpu_when_unavailable(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert TrainerConfig(device="cuda").resolved_device().type == "cpu"


class TestProfiler:
    def test_region_records_wall_time(self) -> None:
        with profile_region("noop") as region:
            sum(range(1000))
        assert region.result is not None
        assert region.result.seconds >= 0.0

    def test_run_profile_averages_epochs(self) -> None:
        profile = RunProfile()
        for seconds in (1.0, 3.0):
            with profile_region("x") as region:
                pass
            assert region.result is not None
            region.result.seconds = seconds
            profile.record(region.result)
        assert profile.seconds_per_epoch == pytest.approx(2.0)
        assert profile.total_seconds == pytest.approx(4.0)

    def test_empty_profile_reports_nan_rather_than_dividing_by_zero(self) -> None:
        import math

        assert math.isnan(RunProfile().seconds_per_epoch)
