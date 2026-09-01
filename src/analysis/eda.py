"""Reusable exploratory analysis for the Knowledge Tracing benchmarks.

The four benchmarks differ enough (question ids present or not, expert graph or
not, sequence lengths spanning two orders of magnitude) that describing each one
ad hoc in its notebook would make the comparison in Chapter 3 unreliable. Every
notebook therefore calls the same functions here, so the numbers that reach the
report are produced by one code path.

Each ``show_*`` function returns a :class:`pandas.DataFrame` (rendered by the
notebook) and each ``plot_*`` function returns a Matplotlib figure it has
already saved under ``reports/figures/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.graph_builder import describe, load_graph, prune
from src.data.loader import get_spec, load_raw
from src.utils.format import fit_to_width, vi_number
from src.utils.paths import LATEX_TABLES_DIR, PROCESSED_DIR
from src.utils.plotting import savefig

PRUNE_THRESHOLDS = (0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
LENGTH_THRESHOLDS = (50, 100, 200, 500)
POSITION_BANDS = (("đầu", 0, 20), ("giữa", 20, 100), ("cuối", 100, 200))


@dataclass
class DatasetView:
    """Lazy accessor over one processed dataset directory."""

    dataset: str

    def __post_init__(self) -> None:
        self.spec = get_spec(self.dataset)
        self.processed_dir = PROCESSED_DIR / self.dataset
        if not (self.processed_dir / "meta.json").exists():
            raise FileNotFoundError(
                f"{self.dataset} is not preprocessed yet. Run: "
                f"uv run python scripts/preprocess.py --dataset {self.dataset}"
            )

    def __repr__(self) -> str:
        meta = self.meta
        return (
            f"<DatasetView {self.dataset}: {meta['n_learners']:,} learners, "
            f"{meta['n_interactions']:,} interactions, {meta['n_concepts']:,} concepts, "
            f"{meta['n_questions']:,} questions>"
        )

    def _read_json(self, name: str) -> dict:
        return json.loads((self.processed_dir / name).read_text(encoding="utf-8"))

    @cached_property
    def meta(self) -> dict:
        return self._read_json("meta.json")

    @cached_property
    def splits(self) -> dict:
        return self._read_json("splits.json")

    @cached_property
    def graph_stats(self) -> dict:
        return self._read_json("graph_stats.json")

    @cached_property
    def arrays(self) -> dict[str, np.ndarray]:
        with np.load(self.processed_dir / "sequences.npz") as payload:
            return {name: payload[name] for name in payload.files}

    @property
    def concepts(self) -> np.ndarray:
        return self.arrays["concepts"]

    @property
    def responses(self) -> np.ndarray:
        return self.arrays["responses"]

    @property
    def mask(self) -> np.ndarray:
        return self.arrays["mask"]

    @property
    def learner_index(self) -> np.ndarray:
        return self.arrays["learner_index"]

    @cached_property
    def window_lengths(self) -> np.ndarray:
        """Interactions per padded window."""
        return self.mask.sum(axis=1)

    @cached_property
    def learner_lengths(self) -> pd.Series:
        """True interactions per learner, summing the windows a learner was cut into."""
        return (
            pd.DataFrame({"learner": self.learner_index, "length": self.window_lengths})
            .groupby("learner")["length"]
            .sum()
        )

    @cached_property
    def overall_accuracy(self) -> float:
        return float(self.responses[self.mask].mean())

    @cached_property
    def per_concept(self) -> pd.DataFrame:
        """Interaction count and accuracy per concept."""
        flat = pd.DataFrame(
            {
                "concept": self.concepts[self.mask].astype(int),
                "response": self.responses[self.mask].astype(int),
            }
        )
        table = flat.groupby("concept")["response"].agg(["size", "mean"])
        table.columns = ["n_interactions", "accuracy"]
        return table


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def show_raw_overview(view: DatasetView) -> pd.DataFrame:
    """Describe the raw source frame, before any cleaning.

    Multi-skill rows are counted with the separator the *spec* declares, not a
    hard-coded ``_``: Junyi's concept ids are exercise names such as
    ``telling_time_0.5``, so a literal underscore search would report all 25.9M
    rows as multi-skill.
    """
    raw = load_raw(view.dataset)
    missing_concept = raw["concept_id"].isna()
    separator = view.spec.multi_skill_separator
    multi_skill = (
        f"{raw['concept_id'].str.contains(separator, regex=False, na=False).sum():,}"
        if separator
        else "không áp dụng (mỗi dòng một khái niệm)"
    )
    rows = [
        ("Số dòng thô", f"{len(raw):,}"),
        ("Số học sinh", f"{raw['learner_id'].nunique():,}"),
        ("Số câu hỏi", f"{raw['question_id'].nunique():,}"),
        ("Số khái niệm thô", f"{raw['concept_id'].nunique():,}"),
        (
            "Dòng thiếu khái niệm",
            f"{missing_concept.sum():,} ({missing_concept.mean():.1%})",
        ),
        ("Dòng gắn nhiều khái niệm", multi_skill),
        ("Có mốc thời gian", "có" if raw["timestamp"].notna().any() else "không"),
    ]
    return pd.DataFrame(rows, columns=["Chỉ số", "Giá trị"])


def show_summary(view: DatasetView) -> pd.DataFrame:
    """The processed-dataset summary that feeds Table 3.1 of the report."""
    meta = view.meta
    lengths = view.learner_lengths
    rows = [
        ("Số học sinh", f"{meta['n_learners']:,}"),
        ("Số chuỗi (sau khi cắt cửa sổ)", f"{meta['n_sequences']:,}"),
        ("Số tương tác", f"{meta['n_interactions']:,}"),
        ("Số khái niệm", f"{meta['n_concepts']:,}"),
        ("Số câu hỏi", f"{meta['n_questions']:,}"),
        ("Tương tác / khái niệm", f"{meta['n_interactions'] / meta['n_concepts']:,.0f}"),
        ("Tỉ lệ trả lời đúng", f"{meta['correct_rate']:.4f}"),
        ("Độ dài chuỗi thật — trung bình", f"{lengths.mean():.1f}"),
        ("Độ dài chuỗi thật — trung vị", f"{lengths.median():.0f}"),
        ("Độ dài chuỗi thật — P95", f"{lengths.quantile(0.95):.0f}"),
        ("Độ dài chuỗi thật — tối đa", f"{lengths.max():,}"),
        ("max_seq_len (cấu hình)", f"{meta['config']['max_seq_len']:,}"),
    ]
    for threshold in LENGTH_THRESHOLDS:
        rows.append((f"Học sinh có > {threshold} tương tác", f"{(lengths > threshold).mean():.1%}"))
    return pd.DataFrame(rows, columns=["Chỉ số", "Giá trị"])


def show_response_stats(view: DatasetView) -> pd.DataFrame:
    """Overall label balance plus how widely concept difficulty spreads."""
    accuracy = view.per_concept["accuracy"]
    frequent = view.per_concept[view.per_concept["n_interactions"] >= 200]
    rows = [
        ("Tỉ lệ đúng tổng thể", f"{view.overall_accuracy:.4f}"),
        ("Tỉ lệ sai", f"{1 - view.overall_accuracy:.4f}"),
        (
            "ACC của bộ đoán theo đa số",
            f"{max(view.overall_accuracy, 1 - view.overall_accuracy):.4f}",
        ),
        ("Độ chính xác khái niệm — trung bình", f"{accuracy.mean():.4f}"),
        ("Độ chính xác khái niệm — độ lệch chuẩn", f"{accuracy.std():.4f}"),
        ("Độ chính xác khái niệm — nhỏ nhất", f"{accuracy.min():.4f}"),
        ("Độ chính xác khái niệm — lớn nhất", f"{accuracy.max():.4f}"),
        (
            "Khái niệm dễ nhất (≥200 tương tác)",
            (
                f"#{frequent['accuracy'].idxmax()} ({frequent['accuracy'].max():.4f})"
                if len(frequent)
                else "n/a"
            ),
        ),
        (
            "Khái niệm khó nhất (≥200 tương tác)",
            (
                f"#{frequent['accuracy'].idxmin()} ({frequent['accuracy'].min():.4f})"
                if len(frequent)
                else "n/a"
            ),
        ),
    ]
    return pd.DataFrame(rows, columns=["Chỉ số", "Giá trị"])


def show_accuracy_by_position(view: DatasetView) -> pd.DataFrame:
    """Accuracy in early / middle / late bands of the sequence.

    If accuracy rises with position, learners are improving and a model must
    track that trend rather than predict a constant.
    """
    rows = []
    for label, low, high in POSITION_BANDS:
        window = view.mask[:, low:high]
        if not window.any():
            continue
        rows.append(
            {
                "vùng": f"{label} ({low}-{high - 1})",
                "tương tác": int(window.sum()),
                "độ chính xác": round(float(view.responses[:, low:high][window].mean()), 4),
            }
        )
    table = pd.DataFrame(rows)
    table.attrs["overall"] = view.overall_accuracy
    return table


def show_graph_stats(view: DatasetView) -> pd.DataFrame:
    """Node/edge/density statistics of every built graph variant."""
    table = pd.DataFrame(view.graph_stats).T
    table.index.name = "biến thể"
    for column in ("n_nodes", "n_edges", "isolated_nodes"):
        table[column] = table[column].astype(int)
    return table.round(4)


def show_prune_sweep(view: DatasetView, graph_type: str = "transition") -> pd.DataFrame:
    """Density curve that RQ2 will move along by pruning graph edges."""
    matrix = load_graph(view.processed_dir, graph_type)
    table = pd.DataFrame([{"threshold": t, **describe(prune(matrix, t))} for t in PRUNE_THRESHOLDS])
    table["n_edges"] = table["n_edges"].astype(int)
    table["isolated_nodes"] = table["isolated_nodes"].astype(int)
    return table[["threshold", "n_edges", "density", "out_degree_mean", "isolated_nodes"]].round(4)


def show_split_integrity(view: DatasetView) -> pd.DataFrame:
    """Per-fold split sizes; the three intersection columns must all be zero."""
    test_learners = set(view.splits["test"]["learner_slots"])
    rows = []
    for fold in view.splits["folds"]:
        train = set(fold["train_learner_slots"])
        valid = set(fold["valid_learner_slots"])
        rows.append(
            {
                "fold": fold["fold"],
                "train_learners": len(train),
                "valid_learners": len(valid),
                "train_seqs": len(fold["train_sequence_rows"]),
                "valid_seqs": len(fold["valid_sequence_rows"]),
                "train∩valid": len(train & valid),
                "train∩test": len(train & test_learners),
                "valid∩test": len(valid & test_learners),
            }
        )
    table = pd.DataFrame(rows)
    table.attrs["n_test_learners"] = len(test_learners)
    table.attrs["n_test_sequences"] = len(view.splits["test"]["sequence_rows"])
    return table


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_sequence_length(view: DatasetView) -> plt.Figure:
    """Histogram plus ECDF of true per-learner sequence length."""
    lengths = view.learner_lengths
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))

    axes[0].hist(lengths, bins=60, color="#4C72B0", edgecolor="white", linewidth=0.4)
    axes[0].set_xlabel("Số tương tác của một học sinh")
    axes[0].set_ylabel("Số học sinh")
    axes[0].set_title("Phân bố độ dài chuỗi")
    for threshold, colour in zip(
        LENGTH_THRESHOLDS, ("#c44e52", "#dd8452", "#55a868", "#8172b3"), strict=True
    ):
        axes[0].axvline(threshold, color=colour, ls="--", lw=1.2, label=f"max_seq_len={threshold}")
    axes[0].legend(fontsize=8)

    ordered = np.sort(lengths.to_numpy())
    axes[1].plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered), color="#4C72B0", lw=1.8)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Số tương tác (thang log)")
    axes[1].set_ylabel("Tỉ lệ tích luỹ học sinh")
    axes[1].set_title("Hàm phân bố tích luỹ (ECDF)")

    fig.suptitle(f"{view.dataset} — độ dài chuỗi làm bài", y=1.04)
    savefig(fig, f"eda_{view.dataset}_sequence_length")
    return fig


def plot_response_distribution(view: DatasetView) -> plt.Figure:
    """Label balance, concept-difficulty spread, and difficulty vs frequency."""
    accuracy = view.overall_accuracy
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))

    axes[0].bar(
        ["Sai (0)", "Đúng (1)"],
        [1 - accuracy, accuracy],
        color=["#c44e52", "#55a868"],
        width=0.55,
    )
    axes[0].set_ylabel("Tỉ lệ")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Phân bố nhãn tổng thể")
    for index, value in enumerate([1 - accuracy, accuracy]):
        axes[0].text(index, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)

    axes[1].hist(
        view.per_concept["accuracy"], bins=30, color="#4C72B0", edgecolor="white", linewidth=0.4
    )
    axes[1].axvline(accuracy, color="#c44e52", ls="--", lw=1.4, label=f"tổng thể = {accuracy:.3f}")
    axes[1].set_xlabel("Độ chính xác của khái niệm")
    axes[1].set_ylabel("Số khái niệm")
    axes[1].set_title("Độ khó phân tán giữa các khái niệm")
    axes[1].legend(fontsize=8)

    axes[2].scatter(
        view.per_concept["n_interactions"],
        view.per_concept["accuracy"],
        s=18,
        alpha=0.65,
        color="#4C72B0",
        edgecolor="none",
    )
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Số tương tác của khái niệm (log)")
    axes[2].set_ylabel("Độ chính xác")
    axes[2].set_title("Độ chính xác vs. tần suất")

    fig.suptitle(f"{view.dataset} — phân bố đúng/sai", y=1.04)
    savefig(fig, f"eda_{view.dataset}_response_distribution")
    return fig


def plot_accuracy_by_position(view: DatasetView) -> plt.Figure:
    """Accuracy against timestep, with sequence survival shaded behind it."""
    positions = np.arange(view.concepts.shape[1])
    counts = view.mask.sum(axis=0)
    accuracy = np.full(view.concepts.shape[1], np.nan)
    for step in positions:
        column = view.mask[:, step]
        if column.sum() >= 30:
            accuracy[step] = view.responses[column, step].mean()

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(positions, accuracy, color="#4C72B0", lw=1.6, label="độ chính xác")
    ax.axhline(
        view.overall_accuracy,
        color="#c44e52",
        ls="--",
        lw=1.2,
        label=f"trung bình = {view.overall_accuracy:.3f}",
    )
    ax.set_xlabel("Vị trí bước thời gian trong chuỗi")
    ax.set_ylabel("Độ chính xác")
    ax.set_title(f"{view.dataset} — độ chính xác theo vị trí (nền tảng RQ1)")
    ax.legend(fontsize=8)

    twin = ax.twinx()
    twin.fill_between(positions, counts, alpha=0.12, color="#4C72B0")
    twin.set_ylabel("Số chuỗi còn dữ liệu", fontsize=9)
    twin.grid(False)

    savefig(fig, f"eda_{view.dataset}_accuracy_by_position")
    return fig


def plot_concept_graph(view: DatasetView, graph_type: str = "transition") -> plt.Figure:
    """Adjacency heat map, out-degree histogram and the pruning trade-off."""
    matrix = load_graph(view.processed_dir, graph_type)
    sweep = show_prune_sweep(view, graph_type)
    core = matrix[1:, 1:]

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))

    image = axes[0].imshow(np.log10(core + 1e-6), cmap="viridis", aspect="auto")
    axes[0].set_title(f"Ma trận '{graph_type}' (log10)")
    axes[0].set_xlabel("khái niệm kế tiếp $j$")
    axes[0].set_ylabel("khái niệm hiện tại $i$")
    fig.colorbar(image, ax=axes[0], fraction=0.046)

    out_degree = (core > 0).sum(axis=1)
    axes[1].hist(out_degree, bins=30, color="#DD8452", edgecolor="white", linewidth=0.4)
    axes[1].set_xlabel("Bậc ra của nút")
    axes[1].set_ylabel("Số khái niệm")
    axes[1].set_title("Phân bố bậc ra")

    axes[2].plot(sweep["density"], sweep["out_degree_mean"], "o-", color="#55A868", lw=1.6)
    for _, row in sweep.iterrows():
        axes[2].annotate(
            f"{row['threshold']:g}",
            (row["density"], row["out_degree_mean"]),
            fontsize=7,
            xytext=(3, 4),
            textcoords="offset points",
        )
    axes[2].set_xlabel(r"Mật độ đồ thị $\rho = |E|/|V|^2$")
    axes[2].set_ylabel("Bậc ra trung bình")
    axes[2].set_title("Quét ngưỡng tỉa cạnh (nhãn = ngưỡng)")

    fig.suptitle(f"{view.dataset} — đồ thị khái niệm", y=1.04)
    # The graph type belongs in the filename: Junyi plots four variants, and a
    # shared name would leave only the last one on disk.
    savefig(fig, f"eda_{view.dataset}_concept_graph_{graph_type}")
    return fig


# ---------------------------------------------------------------------------
# Cross-dataset comparison (Table 3.1 of the report)
# ---------------------------------------------------------------------------


def compare(datasets: list[str] | None = None) -> pd.DataFrame:
    """One row per available benchmark, for the report's dataset table."""
    from src.data.loader import DATASETS

    datasets = datasets or sorted(DATASETS)
    rows = []
    for key in datasets:
        try:
            view = DatasetView(key)
        except FileNotFoundError:
            continue
        meta = view.meta
        lengths = view.learner_lengths
        graph = view.graph_stats.get("transition", {})
        rows.append(
            {
                "dataset": key,
                "learners": meta["n_learners"],
                "interactions": meta["n_interactions"],
                "concepts": meta["n_concepts"],
                "questions": meta["n_questions"],
                "correct_rate": round(meta["correct_rate"], 4),
                "len_median": int(lengths.median()),
                "len_p95": int(lengths.quantile(0.95)),
                "len_max": int(lengths.max()),
                "transition_density": round(float(graph.get("density", float("nan"))), 4),
                "expert_graph": view.spec.has_expert_graph,
            }
        )
    return pd.DataFrame(rows).set_index("dataset")


# ---------------------------------------------------------------------------
# LaTeX export (Table 3.1 of the report)
# ---------------------------------------------------------------------------

_TABLE_TITLES = (
    ("learners", "Học sinh", 0),
    ("interactions", "Tương tác", 0),
    ("concepts", "Khái niệm", 0),
    ("questions", "Câu hỏi", 0),
    ("correct_rate", "Tỉ lệ đúng", 4),
    ("len_median", "Trung vị", 0),
    ("len_p95", "P95", 0),
    ("len_max", "Tối đa", 0),
    ("transition_density", r"$\rho$ transition", 4),
)

_DATASET_LABELS = {
    "assist2009": "ASSISTments2009",
    "assist2017": "ASSISTments2017",
    "statics2011": "Statics2011",
    "junyi": "Junyi Academy",
}

TABLE_ORDER = ("assist2009", "assist2017", "statics2011", "junyi")
"""Row order of Table 3.1: short sequences first, Junyi last as the outlier."""


def _vi_number(value: float, decimals: int) -> str:
    """Format a number Vietnamese-style. Kept as a thin alias so Table 3.1 and the
    Chapter 4 tables cannot disagree about what a comma means."""
    return vi_number(value, decimals)


def dataset_table_latex(frame: pd.DataFrame | None = None) -> str:
    """Render :func:`compare` as a booktabs table for ``\\input`` from Chapter 3.

    Numbers are formatted here rather than in the ``.tex`` file so that the
    report can never drift from ``data/processed/``: re-running the exporter is
    the only way to change them.
    """
    frame = compare() if frame is None else frame
    ordered = [key for key in TABLE_ORDER if key in frame.index]
    frame = frame.loc[ordered + [key for key in frame.index if key not in ordered]]

    header = " & ".join(["Bộ dữ liệu", *(title for _, title, _ in _TABLE_TITLES)])
    body = []
    for key, row in frame.iterrows():
        cells = [_DATASET_LABELS.get(str(key), str(key))]
        cells += [_vi_number(row[column], decimals) for column, _, decimals in _TABLE_TITLES]
        if row["expert_graph"]:
            cells[0] += r"$^{\dagger}$"
        body.append(" & ".join(cells) + r" \\")

    return "\n".join(
        fit_to_width(
            [
                "% Sinh tự động bằng scripts/make_dataset_table.py — không sửa tay.",
                r"\begin{table}[htbp]",
                r"  \centering",
                r"  \caption{Thống kê mô tả bốn bộ dữ liệu sau tiền xử lý. Ba cột độ dài "
                r"chuỗi tính trên chuỗi \emph{thật} của mỗi học sinh, trước khi cắt cửa sổ "
                r"\texttt{max\_seq\_len}.}",
                r"  \label{tab:dataset-stats}",
                r"  \small",
                r"  \begin{tabular}{l" + "r" * len(_TABLE_TITLES) + "}",
                r"    \toprule",
                r"    & \multicolumn{4}{c}{Quy mô} & & \multicolumn{3}{c}{Độ dài chuỗi} & \\",
                r"    \cmidrule(lr){2-5} \cmidrule(lr){7-9}",
                f"    {header} \\\\",
                r"    \midrule",
                *(f"    {line}" for line in body),
                r"    \bottomrule",
                r"  \end{tabular}",
                r"  \par\vspace{2pt}",
                # The row describes the benchmark; the experiments used a subsample of
                # it. Without this sentence a reader takes the 25.9M figure as the
                # amount of data the models actually saw, which it is not.
                r"  \footnotesize $^{\dagger}$ Bộ duy nhất kèm đồ thị tiền đề của chuyên gia. "
                r"Dòng này mô tả \emph{toàn bộ} benchmark; các thực nghiệm ở "
                r"Chương~\ref{ch:thuc-nghiem} huấn luyện trên \emph{mẫu con lấy theo học "
                r"sinh} ($15{.}477$ học sinh, $2{.}114{.}702$ tương tác, $695$ khái niệm) vì "
                r"giới hạn bộ nhớ GPU, xem thêm Mục~\ref{sec:gioi-han-du-lieu}. "
                r"Bảng~\ref{tab:lap-lai} so mẫu con với bản đầy đủ.",
                r"\end{table}",
                "",
            ]
        )
    )


def repetition(processed_dir: Path | None = None) -> pd.DataFrame:
    """How much of each benchmark's next step simply repeats the current one.

    This is the statistic that makes absolute AUC incomparable across benchmarks,
    and incomparable with a published number computed on a different
    preprocessing. On ASSISTments the tutor asks a learner the same skill
    repeatedly until they master it, so a large share of prediction targets carry
    both the same concept *and* the same answer as the step immediately before --
    which a model can get right without representing knowledge at all.

    Two preprocessing choices in this project amplify the effect and must be
    declared next to the number: multi-skill expansion turns one record into
    several consecutive rows sharing an answer, and long sequences are chunked
    rather than truncated. Both are defensible (see the module docstring of
    ``src.data.preprocessor``) and both raise these percentages, which is why
    this project's AUC cannot be read against pyKT's without first matching
    conventions.

    Directories are scanned rather than taken from the dataset registry, so a
    subsample such as ``junyi_sub20000`` -- the variant the experiments actually
    trained on -- gets its own row beside the full benchmark. Showing both is the
    point: it is the only evidence in the report that the subsample resembles the
    dataset it stands in for.
    """
    root = processed_dir or PROCESSED_DIR
    rows = []
    for directory in sorted(root.glob("*")):
        sequences = directory / "sequences.npz"
        if not sequences.is_file():
            continue
        with np.load(sequences) as payload:
            concepts, responses = payload["concepts"], payload["responses"]
            mask = payload["mask"].astype(bool)
        # A target at t+1 counts only when t and t+1 are both real steps.
        valid = mask[:, 1:] & mask[:, :-1]
        total = int(valid.sum())
        if not total:
            continue
        same_concept = (concepts[:, 1:] == concepts[:, :-1]) & valid
        same_answer = (responses[:, 1:] == responses[:, :-1]) & valid
        rows.append(
            {
                "dataset": directory.name,
                "targets": total,
                "repeat_concept": float(same_concept.sum()) / total,
                "repeat_answer": float(same_answer.sum()) / total,
                "repeat_both": float((same_concept & same_answer).sum()) / total,
            }
        )
    return pd.DataFrame(rows).set_index("dataset")


def repetition_table_latex(frame: pd.DataFrame | None = None) -> str:
    """Render :func:`repetition` for Chapter 4's reproduction section."""
    from src.analysis.results import DATASET_LABELS
    from src.utils.format import fit_to_width, vi_number

    frame = repetition() if frame is None else frame
    lines = []
    for key, row in frame.iterrows():
        # A subsample row is indented under the benchmark it stands in for, so
        # the two are never read as two separate datasets.
        base, _, sample = key.partition("_sub")
        label = DATASET_LABELS.get(base, base)
        if sample:
            label = rf"\quad \emph{{mẫu con {vi_number(int(sample), 0)} học sinh}}"
        lines.append(
            rf"    {label} & "
            rf"{vi_number(100 * row['repeat_concept'], 1)}\% & "
            rf"{vi_number(100 * row['repeat_answer'], 1)}\% & "
            rf"{vi_number(100 * row['repeat_both'], 1)}\% & "
            rf"{vi_number(row['targets'], 0)} \\"
        )
    return "\n".join(
        fit_to_width(
            [
                "% Sinh tự động bằng scripts/make_dataset_table.py — không sửa tay.",
                r"\begin{table}[htbp]",
                r"  \centering",
                r"  \caption{Tỉ lệ mục tiêu dự đoán \emph{lặp lại} bước ngay trước nó. Cột "
                r"cuối cùng, tức cột lặp cả khái niệm lẫn đáp án, là phần có thể dự đoán đúng "
                r"mà không cần biểu diễn tri thức nào. Đây là lý do AUC tuyệt đối không so "
                r"sánh chéo được giữa các bộ, và không so sánh được với một con số công bố "
                r"tính trên tiền xử lý khác (Mục~\ref{sec:tai-hien}).}",
                r"  \label{tab:lap-lai}",
                r"  \small",
                r"  \begin{tabular}{lcccr}",
                r"    \toprule",
                r"    Bộ dữ liệu & Lặp khái niệm & Lặp đáp án & Lặp cả hai & Số mục tiêu \\",
                r"    \midrule",
                *lines,
                r"    \bottomrule",
                r"  \end{tabular}",
                r"\end{table}",
                "",
            ]
        )
    )


def export_dataset_table(path: Path | None = None) -> Path:
    """Write :func:`dataset_table_latex` to ``reports/latex/tables/``."""
    path = path or LATEX_TABLES_DIR / "dataset_stats.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dataset_table_latex(), encoding="utf-8")
    (path.parent / "repetition.tex").write_text(repetition_table_latex(), encoding="utf-8")
    return path
