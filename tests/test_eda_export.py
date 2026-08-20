"""Tests for the LaTeX export of Table 3.1.

These run on a synthetic frame so they do not need a preprocessed benchmark.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.analysis.eda import _vi_number, dataset_table_latex


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset": "junyi",
                "learners": 191874,
                "interactions": 25853389,
                "concepts": 722,
                "questions": 2835,
                "correct_rate": 0.8288,
                "len_median": 20,
                "len_p95": 617,
                "len_max": 22067,
                "transition_density": 0.3261,
                "expert_graph": True,
            },
            {
                "dataset": "assist2009",
                "learners": 3884,
                "interactions": 337550,
                "concepts": 123,
                "questions": 17751,
                "correct_rate": 0.6534,
                "len_median": 26,
                "len_p95": 476,
                "len_max": 1295,
                "transition_density": 0.2608,
                "expert_graph": False,
            },
        ]
    ).set_index("dataset")


class TestVietnameseNumbers:
    """The report is written in Vietnamese: '.' groups thousands, ',' is decimal."""

    def test_thousands_use_a_dot(self) -> None:
        assert _vi_number(25853389, 0) == "25.853.389"

    def test_decimals_use_a_comma(self) -> None:
        assert _vi_number(0.8288, 4) == "0,8288"

    def test_both_at_once(self) -> None:
        assert _vi_number(1234.5, 1) == "1.234,5"


class TestDatasetTableLatex:
    def test_rows_follow_the_narrative_order_not_the_alphabet(self, frame) -> None:
        table = dataset_table_latex(frame)
        assert table.index("ASSISTments2009") < table.index("Junyi Academy")

    def test_only_the_expert_graph_dataset_is_daggered(self, frame) -> None:
        table = dataset_table_latex(frame)
        assert r"Junyi Academy$^{\dagger}$" in table
        assert r"ASSISTments2009$^{\dagger}$" not in table

    def test_column_count_matches_the_tabular_spec(self, frame) -> None:
        table = dataset_table_latex(frame)
        row = next(line for line in table.splitlines() if "Junyi Academy" in line)
        assert row.count("&") == 9  # ten columns
        assert "{lrrrrrrrrr}" in table

    def test_numbers_are_formatted_for_the_report_locale(self, frame) -> None:
        table = dataset_table_latex(frame)
        assert "25.853.389" in table
        assert "0,8288" in table
        assert "25,853,389" not in table

    def test_carries_a_do_not_edit_marker(self, frame) -> None:
        """The file is generated; a hand edit would be silently overwritten."""
        assert "không sửa tay" in dataset_table_latex(frame)
