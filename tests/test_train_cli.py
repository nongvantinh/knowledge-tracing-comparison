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
        """GKT and AKT arrive in Phase 2 weeks 6-7; the message must say so.

        Uses --dry-run so the check does not depend on a working CUDA runtime,
        then builds the model directly -- that is the step which must fail.
        """
        from src.models.registry import build_from_config

        config = load_config("akt_assist2009.yaml")
        with pytest.raises(KeyError, match="Registered models"):
            build_from_config(config, n_concepts=124, n_questions=17752)

    def test_the_implemented_models_are_registered(self) -> None:
        from src.models.registry import available

        assert {"dkt", "gkt"} <= set(available())

    def test_a_graph_model_without_a_graph_block_is_refused(
        self, monkeypatch, capsys, tmp_path: Path
    ) -> None:
        """Otherwise GKT falls back to an edgeless graph and reports per-concept
        DKT numbers under a GKT heading -- exactly what would corrupt RQ2."""
        config = load_config("gkt_assist2009.yaml")
        stripped = config.to_dict()
        del stripped["model"]["graph"]
        (tmp_path / "gkt_nograph.yaml").write_text(
            __import__("yaml").safe_dump(stripped), encoding="utf-8"
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train.py",
                "--config",
                str(tmp_path / "gkt_nograph.yaml"),
                "--output-dir",
                str(tmp_path),
            ],
        )
        assert train_cli.main() == 2
        assert "edgeless graph" in capsys.readouterr().out


class TestCudnnPreflight:
    """The probe turns a stack trace minutes into a run into one actionable line."""

    def test_cpu_runs_need_no_probe(self) -> None:
        from src.utils.torch_env import check_cudnn_rnn

        assert check_cudnn_rnn("cpu") is None

    def test_a_version_mismatch_names_the_fix(self) -> None:
        from src.utils.torch_env import _explain, bundled_cudnn_dir

        message = _explain(RuntimeError("cuDNN version incompatibility: compiled against 9.20"))
        assert "LD_LIBRARY_PATH" in message
        assert "--no-cudnn" in message
        directory = bundled_cudnn_dir()
        if directory is not None:
            assert str(directory) in message

    def test_a_non_cudnn_failure_is_passed_through_verbatim(self) -> None:
        from src.utils.torch_env import _explain

        assert "out of memory" in _explain(RuntimeError("CUDA out of memory"))

    def test_disable_cudnn_turns_it_off(self) -> None:
        import torch

        from src.utils.torch_env import disable_cudnn

        was = torch.backends.cudnn.enabled
        try:
            disable_cudnn()
            assert not torch.backends.cudnn.enabled
        finally:
            torch.backends.cudnn.enabled = was
