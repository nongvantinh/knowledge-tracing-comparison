"""Tests for the layered YAML configuration loader.

The layering is what keeps a dataset fact stated once across twelve config
files, so these tests mostly guard the merge rules and the validations that
catch a config which would otherwise produce a quietly wrong run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.utils.config import Config, ConfigError, deep_merge, load_config

MINIMAL = {
    "experiment": {"name": "unit", "seed": 42},
    "data": {"dataset": "assist2009", "max_seq_len": 200, "split": {"strategy": "by_learner"}},
    "model": {"name": "dkt", "hidden_size": 100},
    "train": {
        "batch_size": 64,
        "epochs": 10,
        "learning_rate": 0.001,
        "early_stopping": {"monitor": "valid_auc", "mode": "max", "patience": 5},
    },
    "eval": {"metrics": ["auc"]},
}


def write(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


@pytest.fixture
def base(tmp_path: Path) -> Path:
    return write(tmp_path / "_base.yaml", MINIMAL)


class TestDeepMerge:
    def test_nested_mappings_merge_key_by_key(self) -> None:
        merged = deep_merge({"train": {"epochs": 10, "batch_size": 64}}, {"train": {"epochs": 1}})
        assert merged == {"train": {"epochs": 1, "batch_size": 64}}

    def test_lists_are_replaced_not_concatenated(self) -> None:
        """A half-overridden list is never what anyone means."""
        merged = deep_merge({"seeds": [1, 2, 3]}, {"seeds": [7]})
        assert merged == {"seeds": [7]}

    def test_inputs_are_not_mutated(self) -> None:
        left = {"a": {"b": 1}}
        deep_merge(left, {"a": {"b": 2}})
        assert left == {"a": {"b": 1}}


class TestLayering:
    def test_child_overrides_parent_and_keeps_siblings(self, tmp_path: Path, base: Path) -> None:
        child = write(
            tmp_path / "child.yaml",
            {"_base_": "_base.yaml", "train": {"epochs": 1}},
        )
        config = load_config(child)
        assert config["train.epochs"] == 1
        assert config["train.batch_size"] == 64  # inherited

    def test_several_parents_merge_left_to_right(self, tmp_path: Path, base: Path) -> None:
        write(
            tmp_path / "dataset.yaml", {"data": {"dataset": "junyi"}, "train": {"batch_size": 32}}
        )
        child = write(
            tmp_path / "child.yaml",
            {"_base_": ["_base.yaml", "dataset.yaml"], "model": {"name": "gkt"}},
        )
        config = load_config(child)
        assert config.dataset == "junyi"  # from the second parent
        assert config["train.batch_size"] == 32
        assert config["train.epochs"] == 10  # still from the first
        assert config.model_name == "gkt"

    def test_the_base_key_is_stripped_from_the_result(self, tmp_path: Path, base: Path) -> None:
        child = write(tmp_path / "child.yaml", {"_base_": "_base.yaml"})
        assert "_base_" not in load_config(child).to_dict()

    def test_a_cycle_is_reported_instead_of_recursing_forever(self, tmp_path: Path) -> None:
        write(tmp_path / "a.yaml", {"_base_": "b.yaml", **MINIMAL})
        write(tmp_path / "b.yaml", {"_base_": "a.yaml"})
        with pytest.raises(ConfigError, match="Cyclic"):
            load_config(tmp_path / "a.yaml")

    def test_a_missing_parent_names_the_file_that_asked_for_it(self, tmp_path: Path) -> None:
        child = write(tmp_path / "child.yaml", {"_base_": "nope.yaml", **MINIMAL})
        with pytest.raises(ConfigError, match="child.yaml declares missing"):
            load_config(child)


class TestOverrides:
    def test_dotted_keys_reach_nested_sections(self, tmp_path: Path, base: Path) -> None:
        config = load_config(base, overrides={"train.early_stopping.patience": 3})
        assert config["train.early_stopping.patience"] == 3
        assert config["train.early_stopping.monitor"] == "valid_auc"  # sibling survives

    def test_with_overrides_returns_a_new_object(self, tmp_path: Path, base: Path) -> None:
        config = load_config(base)
        updated = config.with_overrides({"train.epochs": 1})
        assert config["train.epochs"] == 10
        assert updated["train.epochs"] == 1


class TestValidation:
    def test_rejects_interaction_level_splits(self, tmp_path: Path, base: Path) -> None:
        """This is the leakage that inflates published AUC (PLAN task 1.3.3)."""
        with pytest.raises(ConfigError, match="by_learner"):
            load_config(base, overrides={"data.split.strategy": "by_interaction"})

    def test_rejects_a_typo_in_a_section_name(self, tmp_path: Path) -> None:
        """Merging 'trian' silently would leave the real train block at defaults."""
        payload = {**MINIMAL, "trian": {"epochs": 1}}
        with pytest.raises(ConfigError, match="Unknown top-level section"):
            load_config(write(tmp_path / "typo.yaml", payload))

    def test_rejects_a_missing_required_section(self, tmp_path: Path) -> None:
        payload = {key: value for key, value in MINIMAL.items() if key != "model"}
        with pytest.raises(ConfigError, match="Missing required section"):
            load_config(write(tmp_path / "partial.yaml", payload))

    @pytest.mark.parametrize(
        ("key", "value"),
        [("train.epochs", 0), ("train.batch_size", -1), ("train.learning_rate", 0)],
    )
    def test_rejects_non_positive_numbers(self, base: Path, key: str, value: float) -> None:
        with pytest.raises(ConfigError, match="positive"):
            load_config(base, overrides={key: value})

    def test_rejects_monitoring_auc_while_minimising_it(self, base: Path) -> None:
        """mode='min' on an AUC monitor would keep the worst epoch."""
        with pytest.raises(ConfigError, match="worst"):
            load_config(base, overrides={"train.early_stopping.mode": "min"})

    def test_missing_file_says_where_it_looked(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="Config not found"):
            load_config(tmp_path / "absent.yaml")


class TestAccess:
    def test_run_name_falls_back_to_model_and_dataset(self, tmp_path: Path) -> None:
        payload = deep_merge(MINIMAL, {"experiment": {"name": None}})
        config = load_config(write(tmp_path / "anon.yaml", payload))
        assert config.run_name == "dkt_assist2009"

    def test_require_names_the_missing_key(self, base: Path) -> None:
        with pytest.raises(ConfigError, match="model.absent"):
            load_config(base).require("model.absent")

    def test_get_returns_the_default_for_an_absent_key(self, base: Path) -> None:
        assert load_config(base).get("model.absent", "fallback") == "fallback"

    def test_saved_config_round_trips(self, tmp_path: Path, base: Path) -> None:
        """The resolved copy in a result directory is what makes a run reproducible."""
        config = load_config(base)
        saved = config.save(tmp_path / "out" / "config.yaml")
        assert (
            Config(yaml.safe_load(saved.read_text(encoding="utf-8"))).to_dict() == config.to_dict()
        )


class TestShippedConfigs:
    """The files in experiments/configs/ must actually load."""

    @pytest.mark.parametrize("dataset", ["assist2009", "assist2017", "statics2011", "junyi"])
    def test_every_dkt_config_resolves(self, dataset: str) -> None:
        config = load_config(f"dkt_{dataset}.yaml")
        assert config.model_name == "dkt"
        assert config.dataset == dataset
        assert config["train.early_stopping.monitor"] == "valid_auc"

    @pytest.mark.parametrize("name", ["gkt_assist2009", "akt_assist2009"])
    def test_the_other_model_configs_resolve(self, name: str) -> None:
        assert load_config(name).run_name == name

    def test_junyi_declares_the_subsample_it_trains_on(self) -> None:
        """docs/PLAN.md 1.7: the full corpus does not fit the 4 GB GPU."""
        config = load_config("dkt_junyi.yaml")
        assert config["data.subsample_learners"] == 20000
        assert config["data.processed_name"] == "junyi_sub20000"
