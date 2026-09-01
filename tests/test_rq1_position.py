"""Tests for the RQ1-by-position table.

Two bugs shipped in this table before these tests existed, and both were the
same kind: the table was built from a hard-coded shape and an under-specified
row selection, so it stayed syntactically valid while describing the wrong runs.

* The column count was written out as ``{lcccc}`` and outlived a change in the
  number of position bands, leaving an empty column in every row.
* Rows were selected by model alone. The window-sweep variants share a model and
  a dataset with the main run but were trained at ``max_seq_len`` 50 and 100, so
  they have no 101--200 band -- and one of them silently replaced the main run's
  row, blanking the only column the table exists to show.

Both are invisible to a reader and to LaTeX. They are visible to these tests.
"""

from __future__ import annotations

import importlib.util
import sys

import pandas as pd
import pytest

from src.utils.paths import PROJECT_ROOT


def load_module():
    spec = importlib.util.spec_from_file_location(
        "analyse_rq1_cli", PROJECT_ROOT / "scripts" / "analyse_rq1.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["analyse_rq1_cli"] = module
    spec.loader.exec_module(module)
    return module


rq1 = load_module()


def scored(model: str, dataset: str, tag: str = "", **bands: float) -> dict[str, object]:
    row: dict[str, object] = {"model": model, "dataset": dataset, "tag": tag}
    for band, _, _ in rq1.BANDS:
        row[f"{band}_auc"] = bands.get(band)
        row[f"{band}_n"] = bands.get(f"{band}_n", 1000)
    return row


def body(table: str) -> str:
    _, _, rest = table.partition(r"\midrule")
    inner, _, _ = rest.partition(r"\bottomrule")
    assert inner
    return inner


class TestTableShape:
    def test_every_row_declares_the_same_width_as_the_column_spec(self) -> None:
        """The bug that shipped: a trailing '&' past the last real column."""
        frame = pd.DataFrame([scored("dkt", "assist2009", early=0.80, mid=0.81, late=0.82)])
        table = rq1.rq1_table_latex(rq1.summarise_positions(frame))
        spec = table.split(r"\begin{tabular}{")[1].split("}")[0]
        width = len(spec)
        for line in body(table).splitlines():
            stripped = line.strip()
            if not stripped.endswith(r"\\") or r"\addlinespace" in stripped:
                continue
            if r"\multicolumn" in stripped:
                continue
            cells = stripped.removesuffix(r"\\").split("&")
            assert len(cells) == width, f"{len(cells)} cells against spec {spec!r}: {stripped}"

    def test_the_header_matches_the_column_spec_too(self) -> None:
        frame = pd.DataFrame([scored("dkt", "assist2009", early=0.80, mid=0.81, late=0.82)])
        table = rq1.rq1_table_latex(rq1.summarise_positions(frame))
        spec = table.split(r"\begin{tabular}{")[1].split("}")[0]
        header = next(line for line in table.splitlines() if "Mô hình" in line)
        assert len(header.strip().removesuffix(r"\\").split("&")) == len(spec)


class TestRowSelection:
    def test_a_window_variant_never_replaces_the_main_run(self) -> None:
        """The variant has no late band; if it wins the row, the delta vanishes."""
        frame = pd.DataFrame(
            [
                scored("akt", "assist2009", tag="len50", early=0.70, mid=0.71, late=None),
                scored("akt", "assist2009", tag="", early=0.80, mid=0.81, late=0.82),
            ]
        )
        table = rq1.rq1_table_latex(rq1.summarise_positions(frame))
        assert "0,8200" in table, "the main run's late band must be the one reported"
        assert "0,7000" not in table, "a window variant leaked into the position table"

    def test_a_main_run_whose_tag_is_nan_still_wins_its_row(self) -> None:
        """The form the real bug took. In memory an untagged run carries ``""``,
        which sorts first and hides the defect; read back from
        ``rq1_by_position.csv`` the same field is NaN, which sorts *last*, so the
        first alphabetical variant won the row instead. Selecting on the model
        alone is fine until the tag changes representation."""
        frame = pd.DataFrame(
            [
                scored("akt", "assist2009", tag=float("nan"), early=0.80, mid=0.81, late=0.82),
                scored("akt", "assist2009", tag="len100", early=0.70, mid=0.71, late=None),
                scored("akt", "assist2009", tag="len50", early=0.60, mid=0.61, late=None),
            ]
        )
        table = rq1.rq1_table_latex(rq1.summarise_positions(frame))
        assert "0,8200" in table, "the untagged run's late band must be reported"
        assert "0,7000" not in table and "0,6000" not in table

    def test_the_csv_round_trip_selects_the_same_row(self, tmp_path) -> None:
        """Guards the --from-csv path specifically, where the tag becomes NaN."""
        frame = pd.DataFrame(
            [
                scored("akt", "assist2009", tag="", early=0.80, mid=0.81, late=0.82),
                scored("akt", "assist2009", tag="len50", early=0.60, mid=0.61, late=None),
            ]
        )
        path = tmp_path / "rq1_by_position.csv"
        frame.to_csv(path, index=False)
        reloaded = pd.read_csv(path)
        assert reloaded["tag"].isna().any(), "the fixture must reproduce the NaN tag"
        table = rq1.rq1_table_latex(rq1.summarise_positions(reloaded))
        assert "0,8200" in table
        assert "0,6000" not in table

    def test_the_variant_order_in_the_frame_does_not_matter(self) -> None:
        """The original bug was order-dependent, so it looked fine half the time."""
        main = scored("akt", "assist2009", tag="", early=0.80, mid=0.81, late=0.82)
        variant = scored("akt", "assist2009", tag="len100", early=0.70, mid=0.71, late=None)
        first = rq1.rq1_table_latex(rq1.summarise_positions(pd.DataFrame([main, variant])))
        second = rq1.rq1_table_latex(rq1.summarise_positions(pd.DataFrame([variant, main])))
        assert body(first) == body(second)


class TestDelta:
    def test_the_delta_is_late_minus_mid(self) -> None:
        frame = pd.DataFrame([scored("dkt", "statics2011", early=0.75, mid=0.78, late=0.75)])
        table = rq1.rq1_table_latex(rq1.summarise_positions(frame))
        assert "-0,0300" in table

    def test_decay_and_improvement_are_distinguishable_by_sign(self) -> None:
        decays = pd.DataFrame([scored("dkt", "statics2011", early=0.75, mid=0.78, late=0.75)])
        improves = pd.DataFrame([scored("dkt", "assist2017", early=0.69, mid=0.72, late=0.73)])
        assert "-0,0300" in rq1.rq1_table_latex(rq1.summarise_positions(decays))
        assert "0,0100" in rq1.rq1_table_latex(rq1.summarise_positions(improves))

    def test_a_missing_late_band_gives_a_dash_not_a_number(self) -> None:
        frame = pd.DataFrame([scored("dkt", "junyi", early=0.80, mid=0.79, late=None)])
        table = rq1.rq1_table_latex(rq1.summarise_positions(frame))
        assert "--" in body(table)
        assert "nan" not in table.lower()


class TestBandSize:
    def test_the_last_band_size_is_reported(self) -> None:
        """The last band is a different population of learners on every
        benchmark, so a reader needs to know whether it is thin."""
        frame = pd.DataFrame(
            [scored("dkt", "statics2011", early=0.75, mid=0.78, late=0.75, late_n=17376)]
        )
        table = rq1.rq1_table_latex(rq1.summarise_positions(frame))
        assert "17.376" in table

    def test_the_caption_warns_that_bands_are_different_populations(self) -> None:
        """Otherwise a drop reads as memory decay when it may be selection."""
        frame = pd.DataFrame([scored("dkt", "statics2011", early=0.75, mid=0.78, late=0.75)])
        table = rq1.rq1_table_latex(rq1.summarise_positions(frame))
        assert "cùng một nhóm học sinh" in table


class TestSummarise:
    def test_band_sizes_are_aggregated_alongside_the_aucs(self) -> None:
        """They were not, which made the size column silently empty."""
        frame = pd.DataFrame(
            [
                scored("dkt", "assist2009", early=0.80, mid=0.81, late=0.82, late_n=100),
                scored("dkt", "assist2009", early=0.82, mid=0.83, late=0.84, late_n=200),
            ]
        )
        summary = rq1.summarise_positions(frame)
        assert summary.iloc[0]["late_n"] == pytest.approx(150.0)
        assert summary.iloc[0]["late_auc"] == pytest.approx(0.83)

    def test_runs_are_grouped_by_tag_so_variants_stay_separate(self) -> None:
        frame = pd.DataFrame(
            [
                scored("akt", "assist2009", tag="", early=0.80, mid=0.81, late=0.82),
                scored("akt", "assist2009", tag="len50", early=0.70, mid=0.71),
            ]
        )
        assert len(rq1.summarise_positions(frame)) == 2
