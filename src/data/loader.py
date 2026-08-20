"""Dataset registry, acquisition and raw loading.

This module owns everything about *getting* a benchmark onto disk and reading it
into a canonical :class:`pandas.DataFrame`. Cleaning and sequence building live
in :mod:`src.data.preprocessor`; concept-graph construction lives in
:mod:`src.data.graph_builder`.

Canonical raw frame
-------------------
Every ``load_raw`` call returns a frame with these columns, so that downstream
code never needs to know which benchmark it came from:

======================  ==========================================================
``learner_id``          str   -- opaque student identifier
``question_id``         str   -- opaque question/item identifier (may be ``NA``)
``concept_id``          str   -- skill / knowledge-concept identifier (may be ``NA``)
``response``            int8  -- 1 correct, 0 incorrect
``order``               int64 -- monotone within a learner; defines sequence order
``timestamp``           float -- unix seconds if the source provides one, else NaN
======================  ==========================================================

Access status of the four benchmarks
-----------------------------------
Only ASSISTments2009 can be fetched without credentials. The other three sit
behind a sign-up form or a CMU DataShop account, so ``download`` raises
:class:`ManualDownloadRequired` carrying step-by-step instructions instead of
failing with an opaque HTTP error. See ``data/raw/README.md``.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import RAW_DIR

logger = logging.getLogger(__name__)

CANONICAL_COLUMNS = [
    "learner_id",
    "question_id",
    "concept_id",
    "response",
    "order",
    "timestamp",
]

# Google Drive serves large files through this host; ``export=download`` skips
# the interstitial HTML page that the /file/d/<id>/view URL returns.
_GDRIVE_TEMPLATE = "https://drive.usercontent.google.com/download?id={file_id}&export=download"


class ManualDownloadRequired(RuntimeError):
    """Raised when a benchmark cannot be fetched without human credentials."""


class DatasetNotDownloaded(FileNotFoundError):
    """Raised when the raw files for a dataset are absent from ``data/raw``."""


@dataclass(frozen=True)
class DatasetSpec:
    """Everything needed to fetch and read one benchmark.

    Attributes:
        key: Short identifier used on the command line and in config files.
        title: Human-readable name as cited in the report.
        primary_file: File under ``data/raw/<key>/`` that ``load_raw`` reads.
        reader: Callable turning ``data/raw/<key>/`` into the canonical frame.
        url: Direct download URL, or ``None`` when acquisition is gated.
        landing_page: Page a human should visit; always populated.
        manual_steps: Instructions shown when ``url`` is ``None``.
        extra_files: Additional files expected in the raw directory.
        alternative_files: A second, complete set of files that satisfies this
            dataset instead of ``primary_file``. Used where a benchmark is
            distributed in two different formats.
        has_question_ids: Whether the source distinguishes items from concepts.
            AKT's Rasch embedding needs question-level data; when this is
            ``False`` AKT must run in concept-only mode.
        has_expert_graph: Whether the source ships a prerequisite graph, which
            enables the ``prerequisite`` graph variant for GKT.
        multi_skill_separator: Character that joins several skills inside one
            ``concept_id``, or ``None`` when the release tags one skill per row.
            Only ASSISTments2009 collapses skills this way. Setting it wrongly
            is destructive rather than merely wasteful: Junyi's concept ids are
            exercise *names* such as ``telling_time_0.5``, so splitting them on
            ``_`` would invent dozens of nonsense concepts.
    """

    key: str
    title: str
    primary_file: str
    reader: Callable[[Path], pd.DataFrame]
    landing_page: str
    url: str | None = None
    manual_steps: str = ""
    extra_files: tuple[str, ...] = ()
    alternative_files: tuple[str, ...] = ()
    has_question_ids: bool = True
    has_expert_graph: bool = False
    multi_skill_separator: str | None = None
    notes: str = ""

    @property
    def raw_dir(self) -> Path:
        return RAW_DIR / self.key

    @property
    def is_gated(self) -> bool:
        return self.url is None

    def missing_files(self) -> list[str]:
        """Names of expected files that are not present on disk.

        When ``alternative_files`` is set, the dataset counts as complete if
        either the primary set or the alternative set is fully present; the
        report lists whichever set is closer to complete.
        """
        primary_missing = self._missing_from((self.primary_file, *self.extra_files))
        if not self.alternative_files:
            return primary_missing
        alternative_missing = self._missing_from(self.alternative_files)
        if not primary_missing or not alternative_missing:
            return []
        return min(primary_missing, alternative_missing, key=len)

    def _missing_from(self, names: tuple[str, ...]) -> list[str]:
        return [name for name in names if not (self.raw_dir / name).exists()]

    def n_expected_files(self) -> int:
        """How many files the currently satisfiable distribution needs."""
        primary = (self.primary_file, *self.extra_files)
        if not self.alternative_files:
            return len(primary)
        if not self._missing_from(self.alternative_files):
            return len(self.alternative_files)
        if not self._missing_from(primary):
            return len(primary)
        return min(len(primary), len(self.alternative_files))


# ---------------------------------------------------------------------------
# Readers: source-specific column mapping into the canonical frame
# ---------------------------------------------------------------------------


def _finalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce dtypes and column order of a partially built canonical frame."""
    for column in CANONICAL_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    frame = frame[CANONICAL_COLUMNS].copy()
    frame["learner_id"] = frame["learner_id"].astype("string")
    frame["question_id"] = frame["question_id"].astype("string")
    frame["concept_id"] = frame["concept_id"].astype("string")
    frame["response"] = pd.to_numeric(frame["response"], errors="coerce")
    frame["order"] = pd.to_numeric(frame["order"], errors="coerce")
    frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="coerce")
    return frame


def _read_assist2009(raw_dir: Path) -> pd.DataFrame:
    """Read the duplicate-corrected, skill-collapsed ASSISTments2009 CSV.

    The corrected release stores one row per student-problem; a problem tagged
    with several skills carries them collapsed as ``skill1_skill2`` in a single
    row. We keep the collapsed string as the concept id here and let
    :mod:`src.data.preprocessor` decide how to expand it, so that the choice is
    recorded in one place rather than buried in the reader.
    """
    path = raw_dir / "skill_builder_data_corrected_collapsed.csv"
    frame = pd.read_csv(
        path,
        encoding="latin-1",
        low_memory=False,
        usecols=["order_id", "user_id", "problem_id", "skill_id", "correct"],
    )
    return _finalise(
        pd.DataFrame(
            {
                "learner_id": frame["user_id"],
                "question_id": frame["problem_id"],
                "concept_id": frame["skill_id"],
                "response": frame["correct"],
                "order": frame["order_id"],
            }
        )
    )


def _read_assist2017(raw_dir: Path) -> pd.DataFrame:
    """Read the 2017 ASSISTments Data Mining Competition training set.

    Expected columns (pyKT / competition release):
    ``studentId``, ``problemId``, ``skill``, ``correct``, ``startTime``.
    ``startTime`` is used both as sequence order and as a unix timestamp.
    If a downloaded export renames columns, adjust the mapping here only.
    """
    path = raw_dir / "anonymized_full_release_competition_dataset.csv"
    frame = pd.read_csv(
        path,
        low_memory=False,
        usecols=["studentId", "problemId", "skill", "correct", "startTime"],
    )
    return _finalise(
        pd.DataFrame(
            {
                "learner_id": frame["studentId"],
                "question_id": frame["problemId"],
                "concept_id": frame["skill"],
                "response": frame["correct"],
                "order": frame["startTime"],
                "timestamp": frame["startTime"],
            }
        )
    )


def _read_statics2011(raw_dir: Path) -> pd.DataFrame:
    """Read Statics2011, auto-detecting which of two distributions is present.

    The official CMU DataShop export is a tab-separated transaction table. The
    widely redistributed community copy instead uses the DKT triplet format,
    already split into folds. We support both and prefer the official export
    when it is available, because its provenance is stronger.
    """
    datashop = raw_dir / "AllData_student_step_2011F.csv"
    if datashop.exists():
        return _read_statics2011_datashop(datashop)
    return _read_statics2011_triplet(raw_dir)


def _read_statics2011_datashop(path: Path) -> pd.DataFrame:
    """Read the official DataShop student-step export (tab separated).

    Following the pyKT convention, a unique question is the concatenation of
    problem name and step name.
    """
    frame = pd.read_csv(path, sep="\t", low_memory=False)
    question = frame["Problem Name"].astype("string") + "__" + frame["Step Name"].astype("string")
    return _finalise(
        pd.DataFrame(
            {
                "learner_id": frame["Anon Student Id"],
                "question_id": question,
                "concept_id": frame["KC (F2011)"],
                "response": (frame["First Attempt"] == "correct").astype("int8"),
                "order": frame["Step Start Time"],
                "timestamp": pd.to_datetime(frame["Step Start Time"], errors="coerce").astype(
                    "int64", errors="ignore"
                ),
            }
        )
    )


def _read_statics2011_triplet(raw_dir: Path) -> pd.DataFrame:
    """Read the community DKT-triplet distribution of Statics2011.

    Each learner occupies three lines::

        <number of interactions>
        <comma separated question ids>
        <comma separated 0/1 responses>

    Two caveats that must be disclosed in the report:

    * The distribution ships a pre-made train/test split. We deliberately
      concatenate ``STATICS_train.csv`` and ``STATICS_test.csv`` back into the
      full 333-learner population and re-split it ourselves, so that every
      benchmark goes through the same learner-level protocol. The ``train<k>``
      and ``valid<k>`` files are folds *of* ``STATICS_train.csv`` and are
      skipped to avoid counting learners twice.
    * Learner identifiers are absent, so we synthesise them from the file name
      and block position. This is sound only because each block is one
      learner's complete sequence.

    Concepts come from ``STATICS_qid_sid_sname`` (question -> skill), which
    yields 98 concepts over 1223 questions -- so this benchmark carries both
    question-level ids for AKT's Rasch embedding and concept ids for GKT.
    """
    question_to_concept = _read_statics2011_skill_map(raw_dir)

    records: list[pd.DataFrame] = []
    # Only the full train file and the test file; train<k>/valid<k> are folds of
    # the former and would duplicate learners.
    for stem in ("STATICS_train", "STATICS_test"):
        path = raw_dir / f"{stem}.csv"
        if not path.exists():
            continue
        for block, (questions, responses) in enumerate(_iter_triplets(path)):
            records.append(
                pd.DataFrame(
                    {
                        "learner_id": f"{stem}_{block:04d}",
                        "question_id": questions,
                        "concept_id": [question_to_concept.get(q, pd.NA) for q in questions],
                        "response": responses,
                        "order": range(len(questions)),
                    }
                )
            )

    if not records:
        raise DatasetNotDownloaded(
            f"Neither AllData_student_step_2011F.csv nor STATICS_train.csv/STATICS_test.csv "
            f"were found in {raw_dir}."
        )

    frame = pd.concat(records, ignore_index=True)
    logger.info(
        "statics2011 (triplet format): %s learners, %s interactions",
        frame["learner_id"].nunique(),
        len(frame),
    )
    return _finalise(frame)


def _iter_triplets(path: Path):
    """Yield ``(question_ids, responses)`` per learner block of a triplet file."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    for index in range(0, len(lines) - 2, 3):
        declared = int(lines[index])
        questions = lines[index + 1].split(",")
        responses = [int(value) for value in lines[index + 2].split(",")]
        if not declared == len(questions) == len(responses):
            raise ValueError(
                f"{path.name}: block at line {index + 1} declares {declared} interactions "
                f"but carries {len(questions)} questions and {len(responses)} responses."
            )
        yield questions, responses


def _read_statics2011_skill_map(raw_dir: Path) -> dict[str, str]:
    """Map question id -> skill id from ``STATICS_qid_sid_sname`` (tab separated)."""
    path = raw_dir / "STATICS_qid_sid_sname"
    if not path.exists():
        logger.warning(
            "%s is missing: falling back to question-as-concept, which collapses the "
            "98 skills into 1223 concepts and makes GKT's graph meaningless.",
            path.name,
        )
        return {}
    frame = pd.read_csv(path, sep="\t", dtype=str)
    return dict(zip(frame["qid"], frame["skillid"], strict=True))


def _read_junyi(raw_dir: Path) -> pd.DataFrame:
    """Read the Junyi Academy practice log (Chang et al., 2015).

    Two properties of this release drive the implementation:

    *Scale.* The log is 25.9M rows / 2.5 GB. Reading it in one pass peaks above
    10 GB, so it is consumed in chunks, and each chunk is reduced to the
    canonical columns before the next is parsed. Identifiers go through
    ``category`` on the way, which makes the 25.9M string slots share one object
    per distinct id per chunk instead of allocating one per row.

    *Granularity.* ``exercise`` is the knowledge concept -- the 722 observed
    nodes of Junyi's knowledge map, and the level the expert prerequisite graph
    is annotated at. ``problem_type`` names the template a learner met inside an
    exercise, so ``exercise--problem_type`` is the finest item id the release
    offers (2,487 combinations) and is what AKT's Rasch embedding consumes.
    About 44% of rows carry the placeholder type ``0``; those keep the bare
    exercise name rather than inventing a spurious item.
    """
    path = raw_dir / "junyi_ProblemLog_original.csv"
    chunks = pd.read_csv(
        path,
        usecols=["user_id", "exercise", "problem_type", "correct", "time_done"],
        dtype={"exercise": "category", "problem_type": "str"},
        chunksize=_JUNYI_CHUNK_ROWS,
    )
    return _finalise(pd.concat((_junyi_chunk(chunk) for chunk in chunks), ignore_index=True))


_JUNYI_CHUNK_ROWS = 2_000_000
"""Rows parsed at a time; keeps peak resident memory near 3 GB instead of 10 GB."""


def _junyi_chunk(frame: pd.DataFrame) -> pd.DataFrame:
    """Reduce one raw Junyi chunk to the canonical columns."""
    return pd.DataFrame(
        {
            "learner_id": frame["user_id"].astype("category"),
            "question_id": _junyi_question_ids(frame),
            "concept_id": frame["exercise"],
            "response": _junyi_response(frame["correct"]),
            "order": frame["time_done"],
            # time_done is a unix timestamp in microseconds; the canonical frame
            # documents `timestamp` as unix seconds.
            "timestamp": frame["time_done"] / 1_000_000,
        }
    )


_JUNYI_UNTYPED = "0"
"""``problem_type`` placeholder used by exercises that do not record a template."""


def _junyi_question_ids(frame: pd.DataFrame) -> pd.Series:
    """Combine ``exercise`` and ``problem_type`` into a categorical item id.

    Built by pairing category codes rather than concatenating 25.9M strings, so
    the result holds one string per distinct item instead of one per row. Rows
    whose exercise is missing stay missing; :mod:`src.data.preprocessor` drops
    them for want of a concept anyway.
    """
    exercise = frame["exercise"].astype("category")
    problem_type = frame["problem_type"].fillna(_JUNYI_UNTYPED).astype("category")
    exercises, types = exercise.cat.categories, problem_type.cat.categories

    exercise_codes = exercise.cat.codes.to_numpy(dtype="int64")
    type_codes = problem_type.cat.codes.to_numpy(dtype="int64")
    paired = np.where(exercise_codes < 0, -1, exercise_codes * len(types) + type_codes)

    codes, index = np.unique(paired, return_inverse=True)
    # np.unique sorts, so the missing-exercise sentinel -1 (when present) takes
    # slot 0; dropping it shifts every real label down by one and leaves those
    # rows pointing at -1, which from_codes reads as NA.
    n_missing = int((codes < 0).sum())

    def label(code: int) -> str:
        name, template = exercises[code // len(types)], types[code % len(types)]
        return str(name) if template == _JUNYI_UNTYPED else f"{name}--{template}"

    labels = [label(code) for code in codes[n_missing:]]
    return pd.Series(
        pd.Categorical.from_codes(index - n_missing, categories=labels),
        index=frame.index,
    )


def _junyi_response(correct: pd.Series) -> pd.Series:
    """Map Junyi's ``correct`` flag to 1/0.

    The C parser reads the column as ``bool``, but a chunked or dtype-forced
    read leaves the literal strings in place, so both are accepted.
    """
    if correct.dtype == bool:
        return correct.astype("int8")
    return correct.map({True: 1, False: 0, "true": 1, "false": 0, "True": 1, "False": 0})


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_ASSIST2017_STEPS = """\
1. Open https://sites.google.com/view/assistmentsdatamining/dataset
2. Submit the sign-up form linked on that page. The download link arrives by
   e-mail within a few minutes (check the spam folder).
3. Save the training CSV as
   data/raw/assist2017/anonymized_full_release_competition_dataset.csv
"""

_DATASHOP_STEPS = """\
1. Create a free CMU DataShop account at
   https://pslcdatashop.web.cmu.edu/ (menu: Log in -> create account).
2. Open the dataset page below and request access if the project is restricted.
3. Use the "Export" tab to download the transaction / step export.
4. Save the file(s) under data/raw/{key}/ with the name(s) listed in
   data/raw/README.md.
"""

DATASETS: dict[str, DatasetSpec] = {
    "assist2009": DatasetSpec(
        key="assist2009",
        title="ASSISTments 2009-2010 skill builder (duplicate-corrected)",
        primary_file="skill_builder_data_corrected_collapsed.csv",
        reader=_read_assist2009,
        landing_page=(
            "https://sites.google.com/site/assistmentsdata/home/"
            "2009-2010-assistment-data/skill-builder-data-2009-2010"
        ),
        url=_GDRIVE_TEMPLATE.format(file_id="1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE"),
        has_question_ids=True,
        has_expert_graph=False,
        multi_skill_separator="_",
        notes=(
            "The original release contains duplicated records; this is the corrected "
            "one-row-per-student-problem version, with multi-skill items collapsed "
            "into 'skill1_skill2' strings."
        ),
    ),
    "assist2017": DatasetSpec(
        key="assist2017",
        title="ASSISTments 2017 Data Mining Competition",
        primary_file="anonymized_full_release_competition_dataset.csv",
        reader=_read_assist2017,
        landing_page="https://sites.google.com/view/assistmentsdatamining/dataset",
        url=None,
        manual_steps=_ASSIST2017_STEPS,
        has_question_ids=True,
        has_expert_graph=False,
        notes=(
            "Access is free but gated behind a sign-up form; the link is e-mailed. "
            "Use the 'Released Full Dataset' CSV (942,816 interactions), not the "
            "'Competition Training Set' archive shipped alongside it."
        ),
    ),
    "statics2011": DatasetSpec(
        key="statics2011",
        title="OLI Engineering Statics - Fall 2011 (CMU DataShop #507)",
        # The community triplet distribution is what we actually have; the
        # official DataShop export is preferred and used automatically when
        # present. ``alternative_files`` lets ``missing_files`` accept either.
        primary_file="AllData_student_step_2011F.csv",
        alternative_files=("STATICS_train.csv", "STATICS_test.csv", "STATICS_qid_sid_sname"),
        reader=_read_statics2011,
        landing_page="https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=507",
        url=None,
        manual_steps=_DATASHOP_STEPS.format(key="statics2011"),
        has_question_ids=True,
        has_expert_graph=False,
        notes=(
            "Requires a CMU DataShop account for the official export. A widely "
            "redistributed community copy in DKT triplet format is also accepted; "
            "its provenance is weaker and must be disclosed in the report."
        ),
    ),
    "junyi": DatasetSpec(
        key="junyi",
        title="Junyi Academy Math Practicing Log (CMU DataShop #1198)",
        primary_file="junyi_ProblemLog_original.csv",
        reader=_read_junyi,
        landing_page="https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198",
        url=None,
        manual_steps=_DATASHOP_STEPS.format(key="junyi"),
        extra_files=(
            "junyi_Exercise_table.csv",
            "relationship_annotation_training.csv",
            "relationship_annotation_testing.csv",
        ),
        has_question_ids=True,
        has_expert_graph=True,
        notes=(
            "Not part of the pyKT dataset collection. The 'Files' tab holds the "
            "exercise table and the expert prerequisite annotations that enable "
            "the two 'prerequisite' graph variants for GKT. Both annotation files "
            "are used: their train/test split belongs to the original paper's "
            "relationship-prediction task, not to knowledge tracing."
        ),
    ),
}


def get_spec(key: str) -> DatasetSpec:
    """Look up a dataset spec, with a helpful error for unknown keys."""
    try:
        return DATASETS[key]
    except KeyError:
        known = ", ".join(sorted(DATASETS))
        raise KeyError(f"Unknown dataset {key!r}. Known datasets: {known}") from None


# ---------------------------------------------------------------------------
# Acquisition
# ---------------------------------------------------------------------------


def sha256sum(path: Path, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file, for recording dataset provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download(key: str, *, force: bool = False, timeout: int = 60) -> Path:
    """Ensure the raw files for ``key`` are on disk and return their directory.

    Args:
        key: Dataset key from :data:`DATASETS`.
        force: Re-download even if the primary file already exists.
        timeout: Per-read socket timeout in seconds.

    Returns:
        The dataset's raw directory.

    Raises:
        ManualDownloadRequired: The source is gated; the message lists the
            steps a human has to perform.
    """
    spec = get_spec(key)
    spec.raw_dir.mkdir(parents=True, exist_ok=True)
    target = spec.raw_dir / spec.primary_file

    if target.exists() and not force:
        logger.info("%s already present at %s", spec.key, target)
        return spec.raw_dir

    if spec.is_gated:
        raise ManualDownloadRequired(
            f"{spec.title} cannot be downloaded automatically.\n"
            f"Landing page: {spec.landing_page}\n\n{spec.manual_steps}"
        )

    _stream_to_file(spec.url, target, timeout=timeout)  # type: ignore[arg-type]
    logger.info("downloaded %s (%.1f MiB)", target, target.stat().st_size / 2**20)
    return spec.raw_dir


def _stream_to_file(url: str, target: Path, *, timeout: int) -> None:
    """Download ``url`` to ``target`` atomically, streaming to keep memory flat."""
    import requests

    partial = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                handle.write(chunk)
    partial.replace(target)


def load_raw(key: str) -> pd.DataFrame:
    """Read a benchmark from ``data/raw`` into the canonical frame.

    Raises:
        DatasetNotDownloaded: Expected files are missing; the message explains
            how to obtain them.
    """
    spec = get_spec(key)
    missing = spec.missing_files()
    if missing:
        hint = (
            f"Run: uv run python scripts/download_data.py --dataset {spec.key}"
            if not spec.is_gated
            else f"Manual download required.\n{spec.manual_steps}"
        )
        raise DatasetNotDownloaded(
            f"Missing {len(missing)} file(s) for {spec.title} in {spec.raw_dir}: "
            f"{', '.join(missing)}\n{hint}"
        )
    # Log the directory, not primary_file: a reader may use an alternative
    # distribution (see statics2011), and naming a non-existent file misleads.
    logger.info("reading %s from %s", spec.key, spec.raw_dir)
    return spec.reader(spec.raw_dir)


def count_data_rows(path: Path) -> int | None:
    """Return the number of data rows in a text file (header excluded).

    Returns ``None`` when the file is missing.
    """
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        total_lines = sum(1 for _ in handle)
    return max(total_lines - 1, 0)


def inspect_file(path: Path) -> dict[str, object]:
    """Collect size, SHA256 and row count for one on-disk raw file."""
    if not path.is_file():
        return {
            "present": False,
            "size_bytes": None,
            "size_mib": None,
            "sha256": None,
            "rows": None,
        }
    size = path.stat().st_size
    return {
        "present": True,
        "size_bytes": size,
        "size_mib": round(size / 2**20, 2),
        "sha256": sha256sum(path),
        "rows": count_data_rows(path),
    }


def check_datasets() -> pd.DataFrame:
    """Detailed inventory of expected raw files (for ``--check``)."""
    rows: list[dict[str, object]] = []
    for spec in DATASETS.values():
        for filename in (spec.primary_file, *spec.extra_files):
            path = spec.raw_dir / filename
            info = inspect_file(path)
            rows.append(
                {
                    "dataset": spec.key,
                    "file": filename,
                    "present": info["present"],
                    "size_mib": info["size_mib"],
                    "sha256": info["sha256"],
                    "rows": info["rows"],
                    "path": str(path),
                }
            )
    return pd.DataFrame(rows)


def availability() -> pd.DataFrame:
    """Report which benchmarks are on disk, for the EDA notebook and the CLI."""
    rows = []
    for spec in DATASETS.values():
        missing = spec.missing_files()
        expected = spec.n_expected_files()
        rows.append(
            {
                "dataset": spec.key,
                "title": spec.title,
                "auto_download": not spec.is_gated,
                "files_present": expected - len(missing),
                "files_expected": expected,
                "ready": not missing,
                "has_question_ids": spec.has_question_ids,
                "has_expert_graph": spec.has_expert_graph,
            }
        )
    return pd.DataFrame(rows)
