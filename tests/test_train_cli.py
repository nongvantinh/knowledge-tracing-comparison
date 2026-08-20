"""Tests for the training CLI's argument resolution and guardrails.

These exercise the checks that fire *before* a model exists, because those are
exactly the checks that stop a wrong run from looking like a right one.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from src.utils.config import ConfigError, load_config
from src.utils.paths import PROJECT_ROOT


def load_train_module():
    """Import scripts/train.py, which is a script rather than a package module."""
    spec = importlib.util.spec_from_file_location(
        "train_cli", PROJECT_ROOT / "scripts" / "train.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["train_cli"] = module
    spec.loader.exec_module(module)
    return module


train_cli = load_train_module()


def parse(*argv: str):
    return train_cli.build_parser().parse_args(argv)


class TestConfigResolution:
    def test_model_and_dataset_select_the_config_file(self) -> None:
        config = train_cli.resolve_config(parse("--model", "dkt", "--dataset", "junyi"))
        assert config.run_name == "dkt_junyi"

    def test_explicit_config_path_wins(self) -> None:
        config = train_cli.resolve_config(parse("--config", "gkt_assist2009.yaml"))
        assert config.model_name == "gkt"

    def test_neither_form_given_is_an_error(self) -> None:
        with pytest.raises(ConfigError, match="Pass --config"):
            train_cli.resolve_config(parse("--fold", "0"))

    def test_cli_flags_override_the_file(self) -> None:
        config = train_cli.resolve_config(
            parse("--model", "dkt", "--dataset", "assist2009", "--epochs", "3", "--batch-size", "7")
        )
        assert config["train.epochs"] == 3
        assert config["train.batch_size"] == 7

    def test_smoke_shrinks_the_run(self) -> None:
        config = train_cli.resolve_config(
            parse("--model", "dkt", "--dataset", "assist2009", "--smoke")
        )
        assert config["train.epochs"] == 1
        assert config["logging.tensorboard"] is False

    def test_a_flag_contradicting_the_config_is_refused(self) -> None:
        """--model gkt with dkt_*.yaml would silently train the wrong model."""
        with pytest.raises(ConfigError, match="contradicts"):
            train_cli.resolve_config(parse("--config", "dkt_junyi.yaml", "--model", "gkt"))

    def test_dataset_flag_contradicting_the_config_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="contradicts"):
            train_cli.resolve_config(parse("--config", "dkt_junyi.yaml", "--dataset", "assist2009"))


class TestSubsampleGuard:
    """Junyi trains on a subsample; training the full build instead would make the
    report describe a run that never happened."""

    def test_matching_subsample_passes(self) -> None:
        config = load_config("dkt_junyi.yaml")
        train_cli.check_subsample(config, {"config": {"subsample_learners": 20000}})

    def test_mismatched_subsample_is_refused_with_the_fix(self) -> None:
        config = load_config("dkt_junyi.yaml")
        with pytest.raises(ConfigError, match="--max-learners 20000"):
            train_cli.check_subsample(config, {"config": {"subsample_learners": None}})

    def test_datasets_without_a_subsample_are_unaffected(self) -> None:
        config = load_config("dkt_assist2009.yaml")
        train_cli.check_subsample(config, {"config": {"subsample_learners": None}})


@pytest.mark.skipif(
    not (PROJECT_ROOT / "data" / "processed" / "assist2009" / "meta.json").exists(),
    reason="assist2009 has not been preprocessed",
)
class TestDryRunAgainstRealData:
    def test_dry_run_exits_cleanly(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            sys, "argv", ["train.py", "--model", "dkt", "--dataset", "assist2009", "--dry-run"]
        )
        assert train_cli.main() == 0
        assert "dry run" in capsys.readouterr().out

    def test_unregistered_model_exits_with_a_pointer_to_the_plan(
        self, monkeypatch, capsys, tmp_path: Path
    ) -> None:
        """Until Phase 2 weeks 5-7 there is no dkt; the message must say so."""
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train.py",
                "--model",
                "dkt",
                "--dataset",
                "assist2009",
                "--smoke",
                "--output-dir",
                str(tmp_path),
            ],
        )
        code = train_cli.main()
        assert code == 3
        assert "Phase 2" in capsys.readouterr().out
