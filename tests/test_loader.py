"""Tests for the dataset registry and its gating behaviour."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data import loader
from src.data.loader import (
    CANONICAL_COLUMNS,
    DATASETS,
    ManualDownloadRequired,
    _read_assist2017,
    _read_junyi,
    availability,
    check_datasets,
    download,
    get_spec,
)

EXPECTED_KEYS = {"assist2009", "assist2017", "statics2011", "junyi"}


def test_all_four_proposal_benchmarks_are_registered() -> None:
    assert set(DATASETS) == EXPECTED_KEYS


def test_get_spec_lists_known_keys_on_a_typo() -> None:
    with pytest.raises(KeyError, match="assist2009"):
        get_spec("assist2019")


@pytest.mark.parametrize("key", sorted(EXPECTED_KEYS))
def test_every_spec_has_a_landing_page_for_a_human(key: str) -> None:
    assert get_spec(key).landing_page.startswith("https://")


@pytest.mark.parametrize("key", sorted(EXPECTED_KEYS - {"assist2009"}))
def test_gated_datasets_declare_manual_steps(key: str) -> None:
    spec = get_spec(key)
    assert spec.is_gated
    assert spec.manual_steps.strip(), f"{key} is gated but has no instructions"


@pytest.mark.parametrize("key", sorted(EXPECTED_KEYS - {"assist2009"}))
def test_gated_download_explains_itself_instead_of_failing_opaquely(
    key: str, tmp_path, monkeypatch
) -> None:
    """Point RAW_DIR at an empty directory so the result cannot depend on what
    the developer happens to have downloaded already."""
    monkeypatch.setattr(loader, "RAW_DIR", tmp_path)
    with pytest.raises(ManualDownloadRequired) as error:
        download(key)
    assert get_spec(key).landing_page in str(error.value)


def test_present_dataset_is_not_re_downloaded(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(loader, "RAW_DIR", tmp_path)
    spec = get_spec("assist2017")
    spec.raw_dir.mkdir(parents=True)
    (spec.raw_dir / spec.primary_file).write_text("stub", encoding="utf-8")
    assert download("assist2017") == spec.raw_dir  # no ManualDownloadRequired


class TestAlternativeDistributions:
    """statics2011 ships in two formats; either one must satisfy the spec."""

    def test_official_export_alone_is_enough(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(loader, "RAW_DIR", tmp_path)
        spec = get_spec("statics2011")
        spec.raw_dir.mkdir(parents=True)
        (spec.raw_dir / spec.primary_file).write_text("stub", encoding="utf-8")
        assert spec.missing_files() == []
        assert spec.n_expected_files() == 1

    def test_community_triplet_set_alone_is_enough(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(loader, "RAW_DIR", tmp_path)
        spec = get_spec("statics2011")
        spec.raw_dir.mkdir(parents=True)
        for name in spec.alternative_files:
            (spec.raw_dir / name).write_text("stub", encoding="utf-8")
        assert spec.missing_files() == []
        assert spec.n_expected_files() == len(spec.alternative_files)

    def test_a_partial_set_is_still_reported_missing(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(loader, "RAW_DIR", tmp_path)
        spec = get_spec("statics2011")
        spec.raw_dir.mkdir(parents=True)
        (spec.raw_dir / spec.alternative_files[0]).write_text("stub", encoding="utf-8")
        assert spec.missing_files()


class TestStatics2011TripletReader:
    """The community distribution stores three lines per learner."""

    @staticmethod
    def write_triplets(path, blocks) -> None:
        lines = []
        for questions, responses in blocks:
            lines += [str(len(questions)), ",".join(questions), ",".join(map(str, responses))]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @pytest.fixture
    def raw_dir(self, tmp_path):
        directory = tmp_path / "statics2011"
        directory.mkdir()
        self.write_triplets(
            directory / "STATICS_train.csv",
            [(["1", "2", "3"], [1, 0, 1]), (["2", "2"], [0, 0])],
        )
        self.write_triplets(directory / "STATICS_test.csv", [(["3", "1"], [1, 1])])
        (directory / "STATICS_qid_sid_sname").write_text(
            "qid\tskillid\tskillname\n1\t10\ta\n2\t10\ta\n3\t20\tb\n", encoding="utf-8"
        )
        return directory

    def test_each_block_becomes_one_learner(self, raw_dir) -> None:
        frame = loader._read_statics2011(raw_dir)
        assert frame["learner_id"].nunique() == 3
        assert len(frame) == 7

    def test_train_and_test_learners_never_collide(self, raw_dir) -> None:
        """Synthetic ids are prefixed by file, so re-splitting stays leakage free."""
        frame = loader._read_statics2011(raw_dir)
        ids = set(frame["learner_id"])
        assert ids == {"STATICS_train_0000", "STATICS_train_0001", "STATICS_test_0000"}

    def test_questions_map_to_the_98_style_skill_ids(self, raw_dir) -> None:
        frame = loader._read_statics2011(raw_dir)
        pairs = set(zip(frame["question_id"], frame["concept_id"], strict=True))
        assert pairs == {("1", "10"), ("2", "10"), ("3", "20")}
        assert frame["concept_id"].nunique() == 2  # fewer concepts than questions

    def test_order_is_position_within_the_learner_block(self, raw_dir) -> None:
        frame = loader._read_statics2011(raw_dir)
        first = frame[frame["learner_id"] == "STATICS_train_0000"]
        assert first["order"].tolist() == [0, 1, 2]

    def test_official_export_wins_when_both_are_present(self, raw_dir) -> None:
        (raw_dir / "AllData_student_step_2011F.csv").write_text(
            "Anon Student Id\tProblem Name\tStep Name\tKC (F2011)\tFirst Attempt\t"
            "Step Start Time\ns1\tp1\tst1\tkc1\tcorrect\t2011-01-01 00:00:00\n",
            encoding="utf-8",
        )
        frame = loader._read_statics2011(raw_dir)
        assert frame["learner_id"].tolist() == ["s1"]

    def test_a_block_whose_declared_length_lies_is_rejected(self, tmp_path) -> None:
        directory = tmp_path / "statics2011"
        directory.mkdir()
        (directory / "STATICS_train.csv").write_text("5\n1,2\n1,0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="declares 5 interactions"):
            loader._read_statics2011(directory)

    def test_missing_skill_map_falls_back_without_crashing(self, raw_dir) -> None:
        (raw_dir / "STATICS_qid_sid_sname").unlink()
        frame = loader._read_statics2011(raw_dir)
        assert frame["concept_id"].isna().all()


class TestJunyiReader:
    """Junyi is the only benchmark whose concept ids are human-readable names."""

    @pytest.fixture
    def raw_dir(self, tmp_path):
        directory = tmp_path / "junyi"
        directory.mkdir()
        (directory / "junyi_ProblemLog_original.csv").write_text(
            "user_id,exercise,problem_type,problem_number,topic_mode,suggested,review_mode,"
            "time_done,time_taken,time_taken_attempts,correct,count_attempts,hint_used,"
            "count_hints,hint_time_taken_list,earned_proficiency,points_earned\n"
            "12884,telling_time_0.5,analog_word,1,false,false,false,"
            "1420714810324490,4,3&1,false,2,false,0,,false,0\n"
            "12884,telling_time_0.5,digital,2,false,false,false,"
            "1420714910324490,4,3,true,1,false,0,,false,10\n"
            "239464,multiplication_1,0,6,false,false,false,"
            "1403098400836660,2,2,true,1,false,0,,false,14\n",
            encoding="utf-8",
        )
        return directory

    def test_concept_is_the_exercise_name(self, raw_dir) -> None:
        frame = _read_junyi(raw_dir)
        assert frame["concept_id"].tolist() == [
            "telling_time_0.5",
            "telling_time_0.5",
            "multiplication_1",
        ]

    def test_problem_type_refines_the_exercise_into_an_item_id(self, raw_dir) -> None:
        """AKT's Rasch embedding needs items finer than concepts."""
        frame = _read_junyi(raw_dir)
        assert frame["question_id"].tolist()[:2] == [
            "telling_time_0.5--analog_word",
            "telling_time_0.5--digital",
        ]
        assert frame["question_id"].nunique() > frame["concept_id"].nunique()

    def test_placeholder_problem_type_falls_back_to_the_bare_exercise(self, raw_dir) -> None:
        """44% of rows carry type '0'; inventing 'multiplication_1--0' would be a lie."""
        frame = _read_junyi(raw_dir)
        assert frame["question_id"].tolist()[2] == "multiplication_1"

    def test_correct_flag_becomes_zero_or_one(self, raw_dir) -> None:
        assert _read_junyi(raw_dir)["response"].tolist() == [0, 1, 1]

    def test_order_keeps_the_microsecond_clock_but_timestamp_is_seconds(self, raw_dir) -> None:
        frame = _read_junyi(raw_dir)
        assert frame["order"].tolist() == [1420714810324490, 1420714910324490, 1403098400836660]
        assert frame["timestamp"].iloc[0] == pytest.approx(1420714810.32449)

    def test_concept_ids_survive_intact(self, raw_dir) -> None:
        """The preprocessor must not split these on '_'; see PreprocessConfig."""
        assert get_spec("junyi").multi_skill_separator is None


def test_only_assist2009_collapses_several_skills_into_one_id() -> None:
    collapsed = {key for key, spec in DATASETS.items() if spec.multi_skill_separator}
    assert collapsed == {"assist2009"}


def test_only_junyi_ships_an_expert_prerequisite_graph() -> None:
    """This is why the proposal includes Junyi: it is the only prerequisite source."""
    with_graph = {key for key, spec in DATASETS.items() if spec.has_expert_graph}
    assert with_graph == {"junyi"}


def test_availability_reports_one_row_per_dataset() -> None:
    frame = availability()
    assert set(frame["dataset"]) == EXPECTED_KEYS
    assert frame["files_expected"].min() >= 1


def test_canonical_columns_are_the_documented_contract() -> None:
    assert CANONICAL_COLUMNS == [
        "learner_id",
        "question_id",
        "concept_id",
        "response",
        "order",
        "timestamp",
    ]


def test_read_assist2017_maps_competition_columns_to_canonical_frame(
    tmp_path: Path,
) -> None:
    """Mock the gated CSV so we can verify the reader before manual download."""
    raw_dir = tmp_path / "assist2017"
    raw_dir.mkdir()
    csv_path = raw_dir / "anonymized_full_release_competition_dataset.csv"
    csv_path.write_text(
        "studentId,problemId,skill,correct,startTime\n"
        "101,501,algebra,1,1483228800\n"
        "101,502,geometry,0,1483228900\n"
        "202,501,algebra,1,1483229000\n",
        encoding="utf-8",
    )

    frame = _read_assist2017(raw_dir)

    assert list(frame.columns) == CANONICAL_COLUMNS
    assert len(frame) == 3
    assert frame["learner_id"].astype(str).tolist() == ["101", "101", "202"]
    assert frame["question_id"].astype(str).tolist() == ["501", "502", "501"]
    assert frame["concept_id"].tolist() == ["algebra", "geometry", "algebra"]
    assert frame["response"].tolist() == [1, 0, 1]
    assert frame["order"].tolist() == [1483228800, 1483228900, 1483229000]
    assert frame["timestamp"].tolist() == [1483228800, 1483228900, 1483229000]


def test_check_datasets_lists_every_expected_file() -> None:
    inventory = check_datasets()
    expected_rows = sum(1 + len(spec.extra_files) for spec in DATASETS.values())
    assert len(inventory) == expected_rows
    assert set(inventory["dataset"]) == EXPECTED_KEYS


def test_count_data_rows_on_assist2009_when_present() -> None:
    """If assist2009 is on disk, row count should match the published interaction count."""
    spec = get_spec("assist2009")
    path = spec.raw_dir / spec.primary_file
    if not path.is_file():
        pytest.skip("assist2009 not downloaded in this environment")

    row = check_datasets()
    assist_row = row[(row["dataset"] == "assist2009") & (row["file"] == spec.primary_file)].iloc[0]
    assert assist_row["present"]
    assert assist_row["rows"] == 346_860
    assert isinstance(assist_row["sha256"], str)
    assert len(assist_row["sha256"]) == 64
