"""Tests for the Phase 3 matrix runner.

The matrix is worth several days of GPU, so the properties that matter are the
ones that decide whether that time is spent twice or lost: a finished run must
be skipped, the deliberately smaller cells must stay small, and the child
process must inherit the environment that makes cuDNN work.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT


def load_matrix_module():
    spec = importlib.util.spec_from_file_location(
        "matrix_cli", PROJECT_ROOT / "scripts" / "run_experiment_matrix.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["matrix_cli"] = module
    spec.loader.exec_module(module)
    return module


matrix = load_matrix_module()


class TestMatrixShape:
    def test_the_planned_size_matches_the_agreed_budget(self) -> None:
        """DKT and AKT at 3x5 on four datasets, plus GKT on the three it runs."""
        runs = matrix.main_matrix()
        assert len(runs) == 2 * 4 * 15 + 3 * 3

    def test_every_gkt_cell_that_runs_is_deliberately_smaller(self) -> None:
        """One seed and three folds on every dataset it runs on, not only Junyi.
        The full GKT grid measures ~200 GPU-hours against ~30 for this one."""
        for dataset in ("assist2009", "assist2017", "statics2011"):
            cell = [r for r in matrix.main_matrix() if r.model == "gkt" and r.dataset == dataset]
            assert len(cell) == 3, dataset
            assert {run.seed for run in cell} == {42}, dataset
            assert {run.fold for run in cell} == {0, 1, 2}, dataset

    def test_gkt_does_not_run_on_junyi(self) -> None:
        """Dropped on 2026-08-21: ~15.6 h per fold, so the main-matrix and RQ2
        cells together are ~78 h against ~36 h for all the rest of Phase 3. The
        row is absent from Chapter 4 with the measurement given as the reason --
        which is why this must not be re-enabled by accident."""
        assert matrix.RUN_GKT_JUNYI is False
        assert not [r for r in matrix.main_matrix() if r.model == "gkt" and r.dataset == "junyi"]

    def test_the_other_models_still_cover_junyi_in_full(self) -> None:
        """Dropping GKT there must not quietly drop the dataset itself."""
        junyi = [r for r in matrix.main_matrix() if r.dataset == "junyi"]
        assert {run.model for run in junyi} == {"dkt", "akt"}
        assert len(junyi) == 30

    def test_dkt_and_akt_keep_the_full_grid_on_every_dataset(self) -> None:
        """They are the main comparison and they are cheap; reducing them would
        cost the study its tightest intervals to save minutes."""
        runs = matrix.main_matrix()
        for model in ("dkt", "akt"):
            for dataset in matrix.DATASET_ORDER:
                cell = [r for r in runs if r.model == model and r.dataset == dataset]
                assert len(cell) == 15, (model, dataset)

    def test_the_cheap_models_all_run_before_gkt(self) -> None:
        """GKT is 1-2 orders of magnitude slower; running it first would bury
        the complete DKT/AKT picture behind a day of GPU."""
        models = [run.model for run in matrix.main_matrix()]
        assert models.index("gkt") > max(models.index("dkt"), models.index("akt"))
        assert set(models[models.index("gkt") :]) == {"gkt"}

    def test_datasets_run_in_the_agreed_priority_order(self) -> None:
        cheap = [run.dataset for run in matrix.main_matrix() if run.model != "gkt"]
        first_seen = list(dict.fromkeys(cheap))
        assert first_seen == list(matrix.DATASET_ORDER)


class TestVariants:
    def test_rq2_contrasts_the_main_graph_rather_than_repeating_it(self) -> None:
        """`transition` is already the main matrix; re-running it would waste GPU."""
        tags = {run.tag for run in matrix.rq2_variants()}
        assert "transition" not in tags
        assert tags == {"dense"}

    def test_the_junyi_expert_graphs_are_not_run(self) -> None:
        """The study's largest single concession, and the one Chapter 5 is most
        explicit about: RQ2's quantitative claim rests on dense/transition at
        assist2009 and statics2011 only."""
        assert not [r for r in matrix.rq2_variants() if r.dataset == "junyi"]

    def test_the_cheaper_rq2_contrasts_keep_three_folds(self) -> None:
        """dense on assist2009/statics2011 is affordable at three folds, so it
        is not cut down to the Junyi width."""
        for dataset in ("assist2009", "statics2011"):
            cell = [r for r in matrix.rq2_variants() if r.dataset == dataset]
            assert len(cell) == 3, dataset
            assert {run.fold for run in cell} == {0, 1, 2}, dataset

    def test_every_rq2_run_sets_the_graph_it_names(self) -> None:
        for run in matrix.rq2_variants():
            assert ("set", f"model.graph.type={run.tag}") in run.overrides

    def test_rq3_ablates_the_three_components_separately(self) -> None:
        tags = {run.tag for run in matrix.rq3_variants()}
        assert tags == {"no_rasch", "plain_attention", "positional_decay"}

    def test_rq3_ablation_flags_are_booleans_not_strings(self) -> None:
        """`--set model.use_rasch=false` must reach the model as False; the
        string "false" is truthy and would run the opposite ablation."""
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "train_for_matrix", PROJECT_ROOT / "scripts" / "train.py"
        )
        assert spec and spec.loader
        train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train)
        for run in matrix.rq3_variants():
            parsed = train.parse_overrides([value for key, value in run.overrides if key == "set"])
            assert all(value is False for value in parsed.values()), run.tag

    def test_rq1_excludes_gkt(self) -> None:
        """Three window sizes times GKT's cost would dominate the whole budget,
        and the question is about sequence length rather than about graphs."""
        assert "gkt" not in {run.model for run in matrix.rq1_variants()}

    def test_rq1_does_not_repeat_the_main_window(self) -> None:
        assert "len200" not in {run.tag for run in matrix.rq1_variants()}

    def test_no_variant_collides_with_a_main_matrix_run(self) -> None:
        main = {run.name for run in matrix.main_matrix()}
        for build in matrix.VARIANT_SETS.values():
            for run in build():
                assert run.name not in main, run.name

    def test_variant_names_are_unique_across_every_set(self) -> None:
        names = [run.name for build in matrix.VARIANT_SETS.values() for run in build()]
        assert len(names) == len(set(names))


class TestRunIdentity:
    def test_the_seed_is_part_of_the_directory_name(self) -> None:
        """Without it the second seed would silently overwrite the first."""
        run = matrix.Run(model="dkt", dataset="junyi", seed=1337, fold=2)
        assert run.name == "dkt_junyi_seed1337_fold2"

    def test_a_tagged_variant_gets_its_own_directory(self) -> None:
        run = matrix.Run(model="gkt", dataset="junyi", seed=42, fold=0, tag="dense")
        assert run.name == "gkt_junyi_dense_seed42_fold0"

    def test_every_planned_run_has_a_distinct_directory(self) -> None:
        names = [run.name for run in matrix.main_matrix()]
        assert len(names) == len(set(names))

    def test_every_planned_run_points_at_a_config_that_exists(self) -> None:
        for run in matrix.main_matrix():
            assert run.config.exists(), run.config

    def test_the_command_passes_the_seed_and_fold_through(self) -> None:
        command = matrix.Run(model="akt", dataset="junyi", seed=2024, fold=3).command()
        assert "--seed" in command and "2024" in command
        assert "--fold" in command and "3" in command

    def test_a_tagged_run_is_told_where_to_write(self) -> None:
        """Untagged runs let train.py choose; a variant must not land on the main run."""
        command = matrix.Run(model="gkt", dataset="junyi", seed=42, fold=0, tag="dense").command()
        assert "--output-dir" in command


class TestResume:
    def test_a_finished_run_is_recognised(self, tmp_path: Path, monkeypatch) -> None:
        run = matrix.Run(model="dkt", dataset="assist2009", seed=42, fold=0)
        monkeypatch.setattr(matrix, "RESULTS_DIR", tmp_path)
        assert not run.done
        (tmp_path / run.name).mkdir(parents=True)
        (tmp_path / run.name / "metrics.json").write_text("{}")
        assert run.done

    def test_a_directory_without_metrics_is_not_finished(self, tmp_path: Path, monkeypatch) -> None:
        """A crashed run leaves the directory behind; re-running it is the point."""
        run = matrix.Run(model="dkt", dataset="assist2009", seed=42, fold=0)
        monkeypatch.setattr(matrix, "RESULTS_DIR", tmp_path)
        (tmp_path / run.name).mkdir(parents=True)
        assert not run.done


class TestFilter:
    def test_a_filter_selects_several_values(self) -> None:
        selected = matrix.parse_filter("model=dkt,akt")
        assert selected == {"model": {"dkt", "akt"}}

    def test_several_clauses_combine(self) -> None:
        selected = matrix.parse_filter("model=gkt dataset=junyi")
        run = matrix.Run(model="gkt", dataset="junyi", seed=42, fold=0)
        other = matrix.Run(model="gkt", dataset="assist2009", seed=42, fold=0)
        assert matrix.matches(run, selected)
        assert not matrix.matches(other, selected)

    def test_a_numeric_field_filters_by_string(self) -> None:
        selected = matrix.parse_filter("seed=42")
        assert matrix.matches(matrix.Run(model="dkt", dataset="junyi", seed=42, fold=0), selected)
        assert not matrix.matches(
            matrix.Run(model="dkt", dataset="junyi", seed=1337, fold=0), selected
        )

    def test_an_empty_filter_selects_everything(self) -> None:
        run = matrix.Run(model="dkt", dataset="junyi", seed=42, fold=0)
        assert matrix.matches(run, matrix.parse_filter(None))

    def test_a_malformed_filter_is_reported(self) -> None:
        with pytest.raises(SystemExit, match="key=value"):
            matrix.parse_filter("model")


class TestEnvironment:
    def test_the_bundled_cudnn_is_put_ahead_of_the_system_one(self, monkeypatch) -> None:
        """A sweep that dies eight hours in on LD_LIBRARY_PATH is the failure
        this runner exists to avoid."""
        from src.utils.torch_env import bundled_cudnn_dir

        monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/x86_64-linux-gnu")
        environment = matrix.child_environment()
        directory = bundled_cudnn_dir()
        if directory is None:
            pytest.skip("torch does not bundle cuDNN in this environment")
        assert environment["LD_LIBRARY_PATH"].startswith(str(directory))
        assert "/usr/lib/x86_64-linux-gnu" in environment["LD_LIBRARY_PATH"]

    def test_an_unset_path_does_not_produce_a_trailing_separator(self, monkeypatch) -> None:
        monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
        value = matrix.child_environment().get("LD_LIBRARY_PATH", "")
        assert not value.endswith(":")


class TestEstimates:
    def test_runs_without_a_measurement_are_counted_separately(self) -> None:
        """Reporting them as zero would make a multi-day plan look cheap."""
        runs = [
            matrix.Run(model="dkt", dataset="assist2009", seed=42, fold=0),
            matrix.Run(model="gkt", dataset="junyi", seed=42, fold=0),
        ]
        total, unknown = matrix.estimate(runs, {("dkt", "assist2009"): 15.0})
        assert total == 15.0
        assert unknown == 1

    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(15.0, "15s"), (600.0, "10.0min"), (7200.0, "2.0h")],
    )
    def test_durations_are_readable_at_every_scale(self, seconds: float, expected: str) -> None:
        assert matrix.human(seconds) == expected
