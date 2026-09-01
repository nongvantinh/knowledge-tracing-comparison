"""Tests for reading experiments/results/ into Chapter 4's tables.

The failure these guard is quiet and expensive: a table that looks finished but
describes a matrix that is not. Two runs of the same configuration under
different seeds must not collapse into one cell, a cell of three runs must not
be presented as a cell of fifteen, and a GKT row must carry the graph it was
trained on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.analysis.results import (
    RUN_NAME,
    coverage,
    load_runs,
    main_results_latex,
    paired_comparisons,
    rq1_window_table_latex,
    rq2_table_latex,
    rq3_table_latex,
    significance_table_latex,
    summarise,
)
from src.utils.format import vi_number


def write_run(
    root: Path,
    name: str,
    *,
    auc: float = 0.8,
    acc: float = 0.75,
    baseline: float = 0.66,
    model: dict | None = None,
) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    payload = {
        "run_name": name,
        "best_epoch": 5,
        "best_score": auc,
        "stopped_early": True,
        "model": model or {"model": name.split("_")[0], "n_parameters": 1000},
        "valid": {"auc": auc, "acc": acc, "rmse": 0.4, "majority_baseline": baseline},
        "test": {"auc": auc, "acc": acc, "rmse": 0.4, "majority_baseline": baseline},
        "profile": {
            "n_epochs": 10,
            "seconds_per_epoch": 1.0,
            "total_seconds": 10.0,
            "peak_memory_mib": 100.0,
            "n_parameters": 1000,
        },
        "history": [],
    }
    (directory / "metrics.json").write_text(json.dumps(payload))
    return directory


def table_body(table: str) -> str:
    """Just the data rows, without the legend.

    The footnote explains what bold means and therefore contains the word
    ``\\textbf`` itself; a test asserting "nothing is bolded" must look at the
    rows, not at the sentence describing them.
    """
    head, _, rest = table.partition(r"\midrule")
    body, _, _ = rest.partition(r"\bottomrule")
    assert body, "table has no body between \\midrule and \\bottomrule"
    return body


class TestRunNames:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("dkt_assist2009_seed42_fold0", ("dkt", "assist2009", None, "42", "0")),
            ("gkt_junyi_seed1337_fold2", ("gkt", "junyi", None, "1337", "2")),
            (
                "gkt_assist2009_dense_seed42_fold1",
                ("gkt", "assist2009", "dense", "42", "1"),
            ),
            (
                "akt_statics2011_no_rasch_seed2024_fold4",
                ("akt", "statics2011", "no_rasch", "2024", "4"),
            ),
        ],
    )
    def test_a_run_name_decomposes_into_its_identity(self, name: str, expected: tuple) -> None:
        match = RUN_NAME.match(name)
        assert match is not None
        assert (
            match["model"],
            match["dataset"],
            match["tag"],
            match["seed"],
            match["fold"],
        ) == expected

    def test_a_name_without_a_seed_is_rejected(self) -> None:
        """Pre-Phase-3 directories lack the seed and would average wrongly."""
        assert RUN_NAME.match("dkt_assist2009_fold0") is None


class TestLoading:
    def test_each_run_becomes_one_row(self, tmp_path: Path) -> None:
        write_run(tmp_path, "dkt_assist2009_seed42_fold0")
        write_run(tmp_path, "dkt_assist2009_seed1337_fold0")
        runs = load_runs(tmp_path)
        assert len(runs) == 2
        assert set(runs["seed"]) == {42, 1337}

    def test_smoke_runs_are_excluded(self, tmp_path: Path) -> None:
        """One epoch is a wiring check; averaging it in would drag every mean down."""
        write_run(tmp_path, "dkt_assist2009_seed42_fold0")
        write_run(tmp_path, "dkt_assist2009_seed42_fold1_smoke")
        assert len(load_runs(tmp_path)) == 1

    def test_a_run_still_training_is_skipped(self, tmp_path: Path) -> None:
        (tmp_path / "dkt_assist2009_seed42_fold0").mkdir(parents=True)
        assert load_runs(tmp_path).empty

    def test_the_graph_a_gkt_run_used_is_carried_through(self, tmp_path: Path) -> None:
        """isolated_nodes is a mandatory RQ2 column (docs/PLAN.md)."""
        write_run(
            tmp_path,
            "gkt_junyi_seed42_fold0",
            model={"model": "gkt", "graph_density": 0.02, "isolated_concepts": 371},
        )
        row = load_runs(tmp_path).iloc[0]
        assert row["isolated_nodes"] == 371
        assert row["graph_density"] == pytest.approx(0.02)

    def test_an_empty_directory_gives_an_empty_frame(self, tmp_path: Path) -> None:
        assert load_runs(tmp_path).empty


class TestSummary:
    def test_seeds_and_folds_are_averaged_not_overwritten(self, tmp_path: Path) -> None:
        for index, seed in enumerate((42, 1337, 2024)):
            write_run(tmp_path, f"dkt_assist2009_seed{seed}_fold0", auc=0.80 + index / 100)
        summary = summarise(load_runs(tmp_path))
        assert len(summary) == 1
        row = summary.iloc[0]
        assert row["n"] == 3
        assert row["seeds"] == 3
        assert row["test_auc_mean"] == pytest.approx(0.81)
        assert row["test_auc_std"] > 0

    def test_a_tagged_variant_is_a_separate_cell(self, tmp_path: Path) -> None:
        """An RQ2 graph variant must not be averaged into the main result."""
        write_run(tmp_path, "gkt_assist2009_seed42_fold0", auc=0.82)
        write_run(tmp_path, "gkt_assist2009_dense_seed42_fold0", auc=0.79)
        summary = summarise(load_runs(tmp_path))
        assert len(summary) == 2
        assert set(summary["tag"]) == {"", "dense"}

    def test_a_single_run_has_no_standard_deviation(self, tmp_path: Path) -> None:
        write_run(tmp_path, "dkt_assist2009_seed42_fold0")
        assert summarise(load_runs(tmp_path)).iloc[0]["n"] == 1

    def test_the_parameter_count_stays_an_integer(self, tmp_path: Path) -> None:
        write_run(tmp_path, "dkt_assist2009_seed42_fold0")
        assert summarise(load_runs(tmp_path)).iloc[0]["n_parameters"] == 1000

    def test_coverage_counts_only_untagged_runs(self, tmp_path: Path) -> None:
        write_run(tmp_path, "dkt_assist2009_seed42_fold0")
        write_run(tmp_path, "dkt_assist2009_dense_seed42_fold0")
        grid = coverage(load_runs(tmp_path))
        assert grid.loc["dkt", "assist2009"] == 1


class TestLatex:
    def test_the_table_states_how_many_runs_each_cell_holds(self, tmp_path: Path) -> None:
        write_run(tmp_path, "dkt_assist2009_seed42_fold0")
        table = main_results_latex(summarise(load_runs(tmp_path)))
        assert r"\label{tab:main-results}" in table
        assert "DKT" in table

    def test_an_undersized_cell_is_marked(self, tmp_path: Path) -> None:
        """Otherwise a mean over 3 runs reads exactly like a mean over 15."""
        write_run(tmp_path, "gkt_junyi_seed42_fold0")
        table = main_results_latex(summarise(load_runs(tmp_path)))
        assert r"$^{\ast}$" in table
        assert "ngân sách" in table

    def test_a_full_cell_is_not_marked(self, tmp_path: Path) -> None:
        for seed in (42, 1337, 2024):
            for fold in range(5):
                write_run(tmp_path, f"dkt_assist2009_seed{seed}_fold{fold}")
        table = main_results_latex(summarise(load_runs(tmp_path)))
        assert r"$^{\ast}$" not in table

    def test_the_baseline_is_printed_beside_the_accuracy(self, tmp_path: Path) -> None:
        """ACC without it is unreadable: the baseline spans 0.37 to 0.83."""
        write_run(tmp_path, "dkt_assist2009_seed42_fold0", baseline=0.6661)
        assert "baseline 0,6661" in main_results_latex(summarise(load_runs(tmp_path)))

    def test_the_best_model_of_a_dataset_is_bold(self, tmp_path: Path) -> None:
        """A clear lead over a measurable spread is a result, and reads as one."""
        for seed in (42, 1337):
            for fold, jitter in enumerate((0.0, 0.001, -0.001)):
                write_run(
                    tmp_path,
                    f"dkt_assist2009_seed{seed}_fold{fold}",
                    auc=0.75 + jitter,
                    acc=0.70 + jitter,
                )
                write_run(
                    tmp_path,
                    f"akt_assist2009_seed{seed}_fold{fold}",
                    auc=0.85 + jitter,
                    acc=0.80 + jitter,
                )
        table = main_results_latex(summarise(load_runs(tmp_path)))
        assert r"\textbf{0,8500" in table
        assert r"\textbf{0,8000" in table
        assert r"\textbf{0,7500" not in table

    def test_an_exact_tie_bolds_nobody(self, tmp_path: Path) -> None:
        """Breaking the tie by model name would invent a winner."""
        for fold in range(3):
            write_run(tmp_path, f"dkt_assist2009_seed42_fold{fold}", auc=0.80)
            write_run(tmp_path, f"akt_assist2009_seed42_fold{fold}", auc=0.80)
        assert r"\textbf" not in table_body(main_results_latex(summarise(load_runs(tmp_path))))

    def test_a_single_run_never_wins_against_a_replicated_cell(self, tmp_path: Path) -> None:
        """The reduced-GKT failure mode. One GKT run outranking fifteen AKT runs
        by less than AKT's own spread is not a result, and must not be bolded --
        every number in such a table is correct and the table still overclaims."""
        for fold in range(5):
            for seed in (42, 1337, 2024):
                write_run(
                    tmp_path, f"akt_assist2009_seed{seed}_fold{fold}", auc=0.8228 + fold * 1e-3
                )
        write_run(tmp_path, "gkt_assist2009_seed42_fold0", auc=0.8258)
        table = main_results_latex(summarise(load_runs(tmp_path)))
        assert r"\textbf" not in table_body(table)
        assert "0,8258" in table, "the run is still reported, just not crowned"

    def test_a_lead_inside_the_noise_is_not_bolded(self, tmp_path: Path) -> None:
        """Two fully replicated cells, but the margin is smaller than the spread."""
        for fold, jitter in enumerate((0.0, 0.02, -0.02)):
            write_run(tmp_path, f"dkt_assist2009_seed42_fold{fold}", auc=0.80 + jitter)
            write_run(tmp_path, f"akt_assist2009_seed42_fold{fold}", auc=0.801 + jitter)
        assert r"\textbf" not in table_body(main_results_latex(summarise(load_runs(tmp_path))))

    def test_a_lone_model_is_reported_but_not_ranked(self, tmp_path: Path) -> None:
        """With nothing to be better than, "best" is not a claim worth printing."""
        for fold in range(3):
            write_run(tmp_path, f"dkt_assist2009_seed42_fold{fold}", auc=0.80)
        assert r"\textbf" not in table_body(main_results_latex(summarise(load_runs(tmp_path))))


class TestNumberFormat:
    @pytest.mark.parametrize(
        ("value", "decimals", "expected"),
        [
            (0.6661, 4, "0,6661"),
            (2122353, 0, "2.122.353"),
            (1234.5, 1, "1.234,5"),
            (0.0, 2, "0,00"),
        ],
    )
    def test_vietnamese_separators_are_swapped(
        self, value: float, decimals: int, expected: str
    ) -> None:
        assert vi_number(value, decimals) == expected

    def test_a_missing_number_is_not_rendered_as_zero(self) -> None:
        assert vi_number(float("nan"), 2) == "--"

    def test_the_result_never_contains_a_null_byte(self) -> None:
        """The swap must be single-pass; a placeholder character leaks otherwise."""
        assert "\x00" not in vi_number(1234567.891, 3)


class TestRq1WindowTable:
    """The half of RQ1 that comes from retraining at 50, 100 and 200 steps."""

    @staticmethod
    def _sweep(root: Path, model: str, dataset: str, at: dict[int, float]) -> None:
        for window, auc in at.items():
            tag = "" if window == 200 else f"_len{window}"
            for fold in (0, 1, 2):
                write_run(root, f"{model}_{dataset}{tag}_seed42_fold{fold}", auc=auc)

    def test_the_delta_column_is_the_gain_from_a_longer_window(self, tmp_path: Path) -> None:
        self._sweep(tmp_path, "akt", "assist2009", {50: 0.77, 100: 0.79, 200: 0.80})
        table = rq1_window_table_latex(load_runs(tmp_path))
        assert "0,0300" in table, "200 minus 50 is the number RQ1 turns on"

    def test_a_model_that_ignores_extra_history_shows_a_flat_delta(self, tmp_path: Path) -> None:
        """The DKT prediction. A near-zero delta is the finding, not a null result."""
        self._sweep(tmp_path, "dkt", "assist2009", {50: 0.80, 100: 0.80, 200: 0.80})
        assert "0,0000" in rq1_window_table_latex(load_runs(tmp_path))

    def test_the_full_window_column_uses_the_same_runs_as_the_others(self, tmp_path: Path) -> None:
        """The 200 column must not silently borrow the 3x5 main-matrix cell: the
        delta would then mix window length with replication."""
        self._sweep(tmp_path, "akt", "assist2009", {50: 0.70, 100: 0.75, 200: 0.80})
        # Extra main-matrix runs at other seeds and folds, scoring very
        # differently. They must not move the 200 column.
        # 0.4242 is a sentinel chosen not to collide with any AUC or delta the
        # sweep itself can produce, so finding it in the table proves a leak.
        for seed in (1337, 2024):
            for fold in range(5):
                write_run(tmp_path, f"akt_assist2009_seed{seed}_fold{fold}", auc=0.4242)
        table = rq1_window_table_latex(load_runs(tmp_path))
        assert "0,8000" in table, "the 200 column must be the sweep's own runs"
        assert "0,4242" not in table, "runs outside the sweep's seed/folds leaked in"

    def test_a_row_without_every_window_is_omitted(self, tmp_path: Path) -> None:
        """A partial row cannot carry a delta, which is the column that matters."""
        self._sweep(tmp_path, "akt", "assist2009", {50: 0.77, 200: 0.80})
        table = rq1_window_table_latex(load_runs(tmp_path))
        assert "AKT" not in table
        assert "Chưa có" in table, "an incomplete sweep reads as incomplete"

    def test_gkt_is_absent_and_the_caption_says_why(self, tmp_path: Path) -> None:
        """RQ1 excludes GKT by design. A stray GKT sweep run on disk must not
        appear in the table the caption says it is absent from."""
        self._sweep(tmp_path, "akt", "assist2009", {50: 0.77, 100: 0.79, 200: 0.80})
        self._sweep(tmp_path, "gkt", "assist2009", {50: 0.60, 100: 0.61, 200: 0.62})
        table = rq1_window_table_latex(load_runs(tmp_path))
        assert "GKT" in table, "the caption explains the exclusion"
        assert "GKT" not in table_body(table)
        assert "0,6200" not in table, "a stray GKT run leaked into the table"

    def test_no_finished_sweep_produces_an_honest_placeholder(self, tmp_path: Path) -> None:
        table = rq1_window_table_latex(load_runs(tmp_path))
        assert "Chưa có" in table
        assert r"\label{tab:rq1-window}" in table


class TestRq3AblationTable:
    def test_a_dataset_without_ablations_is_omitted(self, tmp_path: Path) -> None:
        """Its baseline alone carries no delta and is already in Table 4.1;
        printing the block would ask the reader a question instead of answering
        one. RQ3 skips Junyi on cost (~17 GPU-hours), and the caption says so."""
        for fold in range(3):
            write_run(tmp_path, f"akt_junyi_seed42_fold{fold}", auc=0.80)
            write_run(tmp_path, f"akt_assist2009_seed42_fold{fold}", auc=0.82)
            write_run(tmp_path, f"akt_assist2009_no_rasch_seed42_fold{fold}", auc=0.81)
        table = rq3_table_latex(summarise(load_runs(tmp_path)))
        assert "ASSISTments2009" in table_body(table)
        assert "Junyi" not in table_body(table)
        assert "Junyi" in table, "the caption must say why it is absent"

    def test_the_delta_is_signed_against_the_full_model(self, tmp_path: Path) -> None:
        for fold in range(3):
            write_run(tmp_path, f"akt_assist2009_seed42_fold{fold}", auc=0.82)
            write_run(tmp_path, f"akt_assist2009_no_rasch_seed42_fold{fold}", auc=0.80)
        table = rq3_table_latex(summarise(load_runs(tmp_path)))
        assert "-0,0200" in table, "removing a component that helps must read negative"


class TestSingleSeedCellsAreNotCrowned:
    """The reduced-GKT case as it actually appeared in Phase 3."""

    def test_a_three_fold_single_seed_lead_is_not_bolded(self, tmp_path: Path) -> None:
        """GKT on assist2009 led AKT by 0.0029 with sigma 0.0004 from three folds
        at one seed, against AKT's 0.0019 from fifteen runs at three. The GKT
        spread omits initialisation variance entirely, so it looked quieter
        without being better measured -- exactly the cell that must not win."""
        for fold in range(3):
            write_run(tmp_path, f"gkt_assist2009_seed42_fold{fold}", auc=0.8257 + fold * 1e-4)
        for seed in (42, 1337, 2024):
            for fold in range(5):
                write_run(
                    tmp_path,
                    f"akt_assist2009_seed{seed}_fold{fold}",
                    auc=0.8228 + (fold - 2) * 1e-3,
                )
        table = main_results_latex(summarise(load_runs(tmp_path)))
        assert r"\textbf" not in table_body(table)
        assert "0,8258" in table, "the cell is still reported in full"  # mean of the three

    def test_a_multi_seed_cell_can_still_win(self, tmp_path: Path) -> None:
        """The rule must not make every table unbolded."""
        for seed in (42, 1337, 2024):
            for fold in range(5):
                write_run(tmp_path, f"akt_statics2011_seed{seed}_fold{fold}", auc=0.80)
                write_run(tmp_path, f"dkt_statics2011_seed{seed}_fold{fold}", auc=0.75)
        assert r"\textbf" in table_body(main_results_latex(summarise(load_runs(tmp_path))))


class TestRq2GraphTable:
    def test_a_dataset_without_a_contrast_is_omitted(self, tmp_path: Path) -> None:
        """RQ2 is a contrast; one graph alone answers nothing and its row is
        already in Table 4.1. Printing it reads as a missing result."""
        for fold in range(3):
            write_run(tmp_path, f"gkt_assist2017_seed42_fold{fold}", auc=0.74)
            write_run(tmp_path, f"gkt_statics2011_seed42_fold{fold}", auc=0.76)
            write_run(tmp_path, f"gkt_statics2011_dense_seed42_fold{fold}", auc=0.77)
        table = rq2_table_latex(summarise(load_runs(tmp_path)))
        assert "Statics2011" in table_body(table)
        assert "ASSISTments2017" not in table_body(table)

    def test_the_isolated_node_count_is_always_printed(self, tmp_path: Path) -> None:
        """A row without it cannot be read: isolated concepts turn GKT into
        per-concept DKT exactly there."""
        for fold in range(3):
            write_run(
                tmp_path,
                f"gkt_junyi_seed42_fold{fold}",
                model={"model": "gkt", "isolated_concepts": 371, "graph_density": 0.01},
            )
            write_run(
                tmp_path,
                f"gkt_junyi_prerequisite_seed42_fold{fold}",
                model={"model": "gkt", "isolated_concepts": 240, "graph_density": 0.02},
            )
        table = rq2_table_latex(summarise(load_runs(tmp_path)))
        assert "371" in table and "240" in table


class TestSignificance:
    @staticmethod
    def _pair(root: Path, dataset: str, dkt: float, akt: float, spread: float = 0.0) -> None:
        for index, (seed, fold) in enumerate([(s, f) for s in (42, 1337, 2024) for f in range(5)]):
            jitter = spread * ((index % 5) - 2)
            write_run(root, f"dkt_{dataset}_seed{seed}_fold{fold}", auc=dkt + jitter)
            write_run(root, f"akt_{dataset}_seed{seed}_fold{fold}", auc=akt + jitter)

    def test_pairing_removes_the_split_variance(self, tmp_path: Path) -> None:
        """The point of pairing: a constant per-fold offset shared by both models
        is large enough to swamp the difference unpaired, and must not affect the
        paired result at all."""
        self._pair(tmp_path, "assist2009", dkt=0.80, akt=0.803, spread=0.02)
        result = paired_comparisons(load_runs(tmp_path))
        row = result[result["dataset"] == "assist2009"].iloc[0]
        assert row["mean_diff"] == pytest.approx(0.003, abs=1e-9)
        assert row["significant"], "a perfectly consistent 0.003 lead is detectable"

    def test_a_cell_with_too_few_pairs_is_not_tested(self, tmp_path: Path) -> None:
        """Below six pairs the signed-rank statistic cannot reach 0.05, so a
        p-value would be arithmetic rather than evidence. Every GKT cell is here."""
        for fold in range(3):
            write_run(tmp_path, f"dkt_statics2011_seed42_fold{fold}", auc=0.70)
            write_run(tmp_path, f"akt_statics2011_seed42_fold{fold}", auc=0.90)
        assert paired_comparisons(load_runs(tmp_path)).empty

    def test_gkt_is_never_tested(self, tmp_path: Path) -> None:
        """Its cells have one seed; a p-value there would dress a scope decision
        up as evidence."""
        self._pair(tmp_path, "assist2009", dkt=0.80, akt=0.82)
        for fold in range(3):
            write_run(tmp_path, f"gkt_assist2009_seed42_fold{fold}", auc=0.99)
        table = significance_table_latex(paired_comparisons(load_runs(tmp_path)))
        assert "GKT" in table, "the caption must say why"
        assert "0,99" not in table

    def test_the_effect_size_separates_real_from_large(self, tmp_path: Path) -> None:
        """Two datasets, both significant, but one difference is ten times the
        other relative to its own noise. d_z separates them; p barely does."""
        for index, (seed, fold) in enumerate([(s, f) for s in (42, 1337, 2024) for f in range(5)]):
            wobble = 0.0004 * ((index % 5) - 2)
            write_run(tmp_path, f"dkt_assist2009_seed{seed}_fold{fold}", auc=0.80)
            write_run(tmp_path, f"akt_assist2009_seed{seed}_fold{fold}", auc=0.801 + wobble)
            write_run(tmp_path, f"dkt_statics2011_seed{seed}_fold{fold}", auc=0.70)
            write_run(tmp_path, f"akt_statics2011_seed{seed}_fold{fold}", auc=0.710 + wobble)
        result = paired_comparisons(load_runs(tmp_path)).set_index("dataset")
        assert result.loc["assist2009", "significant"]
        assert result.loc["statics2011", "significant"]
        assert result.loc["statics2011", "effect"] > result.loc["assist2009", "effect"] * 5

    def test_holm_correction_is_applied_across_datasets(self, tmp_path: Path) -> None:
        """Four benchmarks tested at 0.05 each would expect a false positive one
        time in five, and the report makes a claim per benchmark."""
        for dataset in ("assist2009", "assist2017", "statics2011", "junyi"):
            self._pair(tmp_path, dataset, dkt=0.80, akt=0.82, spread=0.002)
        result = paired_comparisons(load_runs(tmp_path))
        assert (result["holm_p"] >= result["worst_p"] - 1e-12).all()

    def test_a_model_that_is_worse_gets_a_negative_delta(self, tmp_path: Path) -> None:
        self._pair(tmp_path, "assist2009", dkt=0.85, akt=0.80, spread=0.001)
        result = paired_comparisons(load_runs(tmp_path))
        assert result.iloc[0]["mean_diff"] < 0
        assert result.iloc[0]["wins"] == 0


class TestEffectSizeEdgeCase:
    def test_perfectly_constant_differences_report_a_dash_not_infinity(
        self, tmp_path: Path
    ) -> None:
        """Zero measured spread makes d_z infinite, which is an artefact rather
        than an infinitely large effect. The table must not print "inf"."""
        for seed in (42, 1337, 2024):
            for fold in range(5):
                write_run(tmp_path, f"dkt_assist2009_seed{seed}_fold{fold}", auc=0.80)
                write_run(tmp_path, f"akt_assist2009_seed{seed}_fold{fold}", auc=0.82)
        result = paired_comparisons(load_runs(tmp_path))
        assert pd.isna(result.iloc[0]["effect"])
        table = significance_table_latex(result)
        assert "inf" not in table.lower()
        assert "nan" not in table.lower()
