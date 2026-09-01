"""Read ``experiments/results/`` and turn it into the tables Chapter 4 prints.

One rule shapes this module: **a number in the report must come from a result
file, never from a note**. Everything here reads ``metrics.json``, so re-running
the exporter is the only way a table can change, and a table can never describe
a run that did not happen.

Three consequences worth stating, because each is a way the report could mislead
a reader who is doing nothing wrong:

* **Cells differ in size.** GKT on Junyi is one seed and three folds against
  three and five everywhere else, so every table carries an ``n`` and the
  narrower cells are marked. A mean over three runs and a mean over fifteen do
  not deserve the same confidence, and hiding that behind identical formatting
  is the easiest way to overclaim.
* **ACC is meaningless without its baseline.** The majority-class rate runs from
  0.37 on assist2017 to 0.83 on Junyi, so an ACC of 0.78 is excellent on one
  benchmark and worse than a constant on another. Every ACC here is printed
  beside the baseline it must beat.
* **GKT results need their graph.** A concept with no outgoing edge makes GKT
  degenerate into per-concept DKT, so ``isolated_nodes`` is a mandatory column
  of every RQ2 table (docs/PLAN.md). It is read from the result file, which
  recorded the adjacency tensor the run actually trained on.

The standard deviation reported is over runs (seeds x folds), which mixes two
sources of variance -- initialisation and which learners landed in the test
split. That is the quantity a reader needs to judge whether a difference between
two models is real, and it is deliberately not decomposed here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from src.utils.format import fit_to_width, vi_number
from src.utils.paths import CONFIG_DIR, LATEX_TABLES_DIR, RESULTS_DIR

#: ``<model>_<dataset>[_<tag>]_seed<seed>_fold<fold>``. The tag is how an RQ
#: variant (a different graph, an ablation) stays beside the main run without
#: being averaged into it.
RUN_NAME = re.compile(
    r"^(?P<model>[a-z]+)_(?P<dataset>[a-z0-9]+)"
    r"(?:_(?P<tag>.+?))?"
    r"_seed(?P<seed>\d+)_fold(?P<fold>\d+)$"
)

DATASET_ORDER = ("assist2009", "assist2017", "statics2011", "junyi")
MODEL_ORDER = ("dkt", "gkt", "akt")

DATASET_LABELS = {
    "assist2009": "ASSISTments2009",
    "assist2017": "ASSISTments2017",
    "statics2011": "Statics2011",
    "junyi": "Junyi Academy",
}
MODEL_LABELS = {"dkt": "DKT", "gkt": "GKT", "akt": "AKT"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _flatten(name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    match = RUN_NAME.match(name)
    if match is None or payload.get("test") is None:
        return None
    test, profile = payload["test"], payload.get("profile", {})
    model = payload.get("model", {})
    return {
        "run": name,
        "model": match["model"],
        "dataset": match["dataset"],
        "tag": match["tag"] or "",
        "seed": int(match["seed"]),
        "fold": int(match["fold"]),
        "test_auc": test["auc"],
        "test_acc": test["acc"],
        "test_rmse": test["rmse"],
        "baseline": test["majority_baseline"],
        "valid_auc": payload["valid"]["auc"],
        "best_epoch": payload["best_epoch"],
        "n_epochs": profile.get("n_epochs"),
        "seconds_per_epoch": profile.get("seconds_per_epoch"),
        "total_seconds": profile.get("total_seconds"),
        "peak_memory_mib": profile.get("peak_memory_mib"),
        "n_parameters": profile.get("n_parameters"),
        "graph_density": model.get("graph_density"),
        "isolated_nodes": model.get("isolated_concepts"),
        "use_rasch": model.get("use_rasch"),
        "monotonic_attention": model.get("monotonic_attention"),
    }


def load_runs(results_dir: Path | None = None) -> pd.DataFrame:
    """One row per finished run.

    Smoke runs are excluded: they are wiring checks of a single epoch and would
    drag every mean down if they were averaged in.
    """
    root = results_dir or RESULTS_DIR
    rows = []
    for directory in sorted(root.glob("*_seed*_fold*")):
        if directory.name.endswith("_smoke"):
            continue
        metrics = directory / "metrics.json"
        if not metrics.exists():
            continue
        try:
            payload = json.loads(metrics.read_text())
        except json.JSONDecodeError:
            continue
        row = _flatten(directory.name, payload)
        if row is not None:
            rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["dataset", "model", "tag", "seed", "fold"]).reset_index(drop=True)


AGGREGATED = (
    "test_auc",
    "test_acc",
    "test_rmse",
    "baseline",
    "seconds_per_epoch",
    "peak_memory_mib",
    "total_seconds",
    "best_epoch",
    "n_epochs",
)


def summarise(
    runs: pd.DataFrame | None = None, *, by: tuple[str, ...] = ("model", "dataset", "tag")
) -> pd.DataFrame:
    """Mean and standard deviation per cell, with the run count kept.

    ``n`` is not decoration: Phase 3 runs cells of 15 and cells of 3, and a
    table that hides the difference invites a reader to compare them as equals.
    """
    runs = load_runs() if runs is None else runs
    if runs.empty:
        return runs

    grouped = runs.groupby(list(by), dropna=False)
    summary = grouped[list(AGGREGATED)].agg(["mean", "std"])
    summary.columns = [f"{column}_{statistic}" for column, statistic in summary.columns]
    summary["n"] = grouped.size()
    for column in ("n_parameters", "graph_density", "isolated_nodes"):
        # Constant within a cell by construction; taking the first keeps the
        # integer an integer instead of turning a node count into 0.0.
        summary[column] = grouped[column].first()
    summary["seeds"] = grouped["seed"].nunique()
    summary["folds"] = grouped["fold"].nunique()
    return summary.reset_index()


def coverage(runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """How much of the main matrix is finished, as a model x dataset grid."""
    runs = load_runs() if runs is None else runs
    if runs.empty:
        return pd.DataFrame()
    main = runs[runs["tag"] == ""]
    grid = main.pivot_table(index="model", columns="dataset", values="run", aggfunc="count")
    ordered_rows = [model for model in MODEL_ORDER if model in grid.index]
    ordered_columns = [dataset for dataset in DATASET_ORDER if dataset in grid.columns]
    return grid.loc[ordered_rows, ordered_columns].fillna(0).astype(int)


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------


def _mean_std(row: pd.Series, column: str, decimals: int = 4) -> str:
    mean, deviation = row.get(f"{column}_mean"), row.get(f"{column}_std")
    if pd.isna(mean):
        return "--"
    if pd.isna(deviation) or row.get("n", 0) < 2:
        return vi_number(mean, decimals)
    return rf"{vi_number(mean, decimals)} $\pm$ {vi_number(deviation, decimals)}"


def _cell(summary: pd.DataFrame, model: str, dataset: str) -> pd.Series | None:
    match = summary[
        (summary["model"] == model) & (summary["dataset"] == dataset) & (summary["tag"] == "")
    ]
    return None if match.empty else match.iloc[0]


class _Contender(NamedTuple):
    """One model's cell in a dataset, as the bolding rule needs to see it."""

    mean: float
    deviation: float | None
    seeds: int


def _best(summary: pd.DataFrame, dataset: str, column: str, decimals: int = 4) -> str | None:
    """Model with the highest mean in this dataset, for bolding -- but only when
    the lead is larger than the spread it has to clear.

    Bold type is a claim: *this model is the best one on this benchmark*. Phase 3
    runs cells of fifteen runs beside cells of one (GKT is reduced on every
    dataset; see ``scripts/run_experiment_matrix.py``), and a mean over one run
    can outrank a mean over fifteen by less than the fifteen-run cell's own
    standard deviation. Bolding that is how a table overclaims while every
    number in it is correct -- which is the failure mode this module exists to
    prevent, so the rule is deliberately conservative:

    * A cell with **no standard deviation cannot win**. One run gives no estimate
      of its own spread, so its lead cannot be shown to be a lead. It is still
      printed, and still marked ``*``; it just is not bolded.
    * A cell **spanning a single seed cannot win** either. Its spread is measured
      across folds only, so it omits initialisation variance and is not the same
      quantity as a three-seed cell's spread -- comparing the two as if they were
      would let the cell with the *less* thoroughly measured variance win on the
      strength of having looked quieter. Every GKT cell in Phase 3 is in this
      position.
    * The leader's margin over the runner-up must **exceed the largest spread
      measured among the two**. A margin inside the noise is not a ranking.
    * An exact tie at printed precision bolds nobody. Breaking it by any other
      rule -- alphabetical, dictionary order -- would invent a winner.

    Returns ``None`` when nothing qualifies. A dataset whose ranking is not yet
    established should print without bold, and does.
    """
    scores: dict[str, _Contender] = {}
    for model in MODEL_ORDER:
        cell = _cell(summary, model, dataset)
        if cell is None or pd.isna(cell[f"{column}_mean"]):
            continue
        deviation = cell.get(f"{column}_std")
        scores[model] = _Contender(
            mean=round(float(cell[f"{column}_mean"]), decimals),
            deviation=None if pd.isna(deviation) else float(deviation),
            seeds=int(cell.get("seeds", 0) or 0),
        )
    if len(scores) < 2:
        # Nothing to be better than. One model alone is reported, not ranked.
        return None

    ranked = sorted(scores.items(), key=lambda item: item[1].mean, reverse=True)
    (leader, best), (_, second) = ranked[0], ranked[1]
    if best.mean == second.mean:
        return None
    if best.deviation is None or best.seeds < 2:
        # A single-seed cell reports the spread across folds only, so its
        # deviation omits initialisation variance and understates its own
        # uncertainty -- it is not comparable with a three-seed cell's spread and
        # cannot support a claim of being best. This is the same policy Chapter 4
        # states in prose: comparisons involving a reduced cell are reported as a
        # direction, and a direction is not printed in bold.
        return None
    noise = max(best.deviation, second.deviation if second.deviation is not None else 0.0)
    return leader if (best.mean - second.mean) > noise else None


def main_results_latex(summary: pd.DataFrame | None = None) -> str:
    """Table 4.1: AUC and ACC of the three models on the four benchmarks."""
    summary = summarise() if summary is None else summary
    lines: list[str] = []
    narrow: list[str] = []

    for dataset in DATASET_ORDER:
        cells = {model: _cell(summary, model, dataset) for model in MODEL_ORDER}
        if all(cell is None for cell in cells.values()):
            continue
        baseline = next(
            (cell["baseline_mean"] for cell in cells.values() if cell is not None), float("nan")
        )
        lines.append(
            rf"    \multicolumn{{6}}{{l}}{{\textit{{{DATASET_LABELS[dataset]}}} "
            rf"(baseline {vi_number(baseline, 4)})}} \\"
        )
        best_auc = _best(summary, dataset, "test_auc")
        best_acc = _best(summary, dataset, "test_acc")
        for model in MODEL_ORDER:
            cell = cells[model]
            if cell is None:
                lines.append(rf"    \quad {MODEL_LABELS[model]} & -- & -- & -- & -- & -- \\")
                continue
            auc, acc = _mean_std(cell, "test_auc"), _mean_std(cell, "test_acc")
            if model == best_auc:
                auc = rf"\textbf{{{auc}}}"
            if model == best_acc:
                acc = rf"\textbf{{{acc}}}"
            size = f"{int(cell['seeds'])}$\\times${int(cell['folds'])}"
            if int(cell["n"]) < 15:
                size += r"$^{\ast}$"
                narrow.append(f"{MODEL_LABELS[model]}/{DATASET_LABELS[dataset]}")
            lines.append(
                rf"    \quad {MODEL_LABELS[model]} & {auc} & {acc} & "
                rf"{_mean_std(cell, 'test_rmse')} & {int(cell['n'])} & {size} \\"
            )
        lines.append(r"    \addlinespace")

    # The bold rule is explained in the table itself, not only in the prose: a
    # reader comparing a 1-run cell against a 15-run cell needs to know why the
    # larger number is not the bolded one.
    note = r"  \par\vspace{2pt}\footnotesize "
    if narrow:
        note += (
            r"$^{\ast}$ Ô có số lần chạy ít hơn $3 \times 5$; xem ghi chú về ngân "
            r"sách tính toán (Mục~\ref{subsec:han-che-ngan-sach}). "
        )
    note += (
        r"\textbf{In đậm} = tốt nhất trên bộ đó, và chỉ được in khi khoảng cách so "
        r"với mô hình đứng thứ hai lớn hơn độ lệch chuẩn đo được. Ô chạy trên "
        r"\emph{một seed duy nhất} không bao giờ được in đậm: độ lệch chuẩn của nó "
        r"chỉ tính qua các fold nên bỏ sót biến thiên do khởi tạo, tức trông ổn định "
        r"hơn mà không phải được đo kỹ hơn. Ô như vậy vẫn được báo cáo đầy đủ, chỉ "
        r"không được coi là thắng."
    )
    return "\n".join(
        fit_to_width(
            [
                "% Sinh tự động bằng scripts/aggregate_results.py — không sửa tay.",
                r"\begin{table}[htbp]",
                r"  \centering",
                r"  \caption{Kết quả trên tập kiểm tra của ba mô hình, trung bình $\pm$ độ "
                r"lệch chuẩn qua các lần chạy (seed $\times$ fold). ACC phải được đọc cùng "
                r"baseline đoán theo đa số của từng bộ.}",
                r"  \label{tab:main-results}",
                r"  \small",
                r"  \begin{tabular}{lcccrc}",
                r"    \toprule",
                r"    Mô hình & AUC & ACC & RMSE & $n$ & seed$\times$fold \\",
                r"    \midrule",
                *lines,
                r"    \bottomrule",
                r"  \end{tabular}",
                note,
                r"\end{table}",
                "",
            ]
        )
    )


def cost_table_latex(summary: pd.DataFrame | None = None) -> str:
    """Table 4.2: the three cost axes, which rank the models differently."""
    summary = summarise() if summary is None else summary
    lines: list[str] = []

    for dataset in DATASET_ORDER:
        cells = {model: _cell(summary, model, dataset) for model in MODEL_ORDER}
        if all(cell is None for cell in cells.values()):
            continue
        lines.append(rf"    \multicolumn{{5}}{{l}}{{\textit{{{DATASET_LABELS[dataset]}}}}} \\")
        for model in MODEL_ORDER:
            cell = cells[model]
            if cell is None:
                lines.append(rf"    \quad {MODEL_LABELS[model]} & -- & -- & -- & -- \\")
                continue
            lines.append(
                rf"    \quad {MODEL_LABELS[model]} & "
                rf"{vi_number(cell['n_parameters'], 0)} & "
                rf"{_mean_std(cell, 'seconds_per_epoch', 2)} & "
                rf"{vi_number(cell['peak_memory_mib_mean'], 0)} & "
                rf"{vi_number(cell['total_seconds_mean'] / 60, 1)} \\"
            )
        lines.append(r"    \addlinespace")

    return "\n".join(
        fit_to_width(
            [
                "% Sinh tự động bằng scripts/aggregate_results.py — không sửa tay.",
                r"\begin{table}[htbp]",
                r"  \centering",
                r"  \caption{Chi phí tính toán trên ba trục. Ba mô hình \emph{xếp hạng khác "
                r"nhau} trên ba trục này, nên không trục nào một mình mô tả đúng đánh đổi.}",
                r"  \label{tab:cost}",
                r"  \small",
                r"  \begin{tabular}{lrrrr}",
                r"    \toprule",
                r"    Mô hình & Tham số & Giây/epoch & Đỉnh VRAM (MiB) & Phút/fold \\",
                r"    \midrule",
                *lines,
                r"    \bottomrule",
                r"  \end{tabular}",
                r"\end{table}",
                "",
            ]
        )
    )


GRAPH_LABELS = {
    "": "transition (học từ dữ liệu)",
    "dense": "dense (mọi cặp)",
    "prerequisite": "prerequisite (bản đồ chuyên gia)",
    "prerequisite_annotated": "prerequisite\\_annotated (gán nhãn đám đông)",
}

ABLATION_LABELS = {
    "": "AKT đầy đủ",
    "no_rasch": "− nhúng Rasch",
    "plain_attention": "− suy giảm khoảng cách",
    "positional_decay": "− ngữ cảnh (dùng khoảng cách vị trí)",
}


def rq2_table_latex(summary: pd.DataFrame | None = None) -> str:
    """RQ2: GKT across graph variants, with the isolated-node count beside each.

    ``isolated_nodes`` is not optional decoration. A concept with no outgoing
    edge receives no message, so GKT updates only that concept's own state --
    which is per-concept DKT. On Junyi's crowd-annotated graph that is 371 of
    722 concepts, so a row there reports "GKT on half the concepts and DKT on
    the rest", and a reader who cannot see the count has no way to know.
    """
    summary = summarise() if summary is None else summary
    gkt = summary[summary["model"] == "gkt"]
    lines: list[str] = []

    for dataset in DATASET_ORDER:
        rows = gkt[gkt["dataset"] == dataset]
        if len(rows) < 2:
            # RQ2 is a contrast. A dataset with only its main-matrix graph has
            # nothing to contrast against, and its lone row is already in
            # Table 4.1; printing it here would look like a missing result rather
            # than a benchmark the sweep deliberately did not contrast.
            continue
        lines.append(rf"    \multicolumn{{6}}{{l}}{{\textit{{{DATASET_LABELS[dataset]}}}}} \\")
        for _, row in rows.sort_values("tag").iterrows():
            isolated = row["isolated_nodes"]
            isolated_cell = "--" if pd.isna(isolated) else vi_number(isolated, 0)
            lines.append(
                rf"    \quad {GRAPH_LABELS.get(row['tag'], row['tag'])} & "
                rf"{_mean_std(row, 'test_auc')} & "
                rf"{_mean_std(row, 'test_acc')} & "
                rf"{vi_number(row['graph_density'], 4)} & "
                rf"{isolated_cell} & {int(row['n'])} \\"
            )
        lines.append(r"    \addlinespace")

    if not lines:
        lines = [r"    \multicolumn{6}{c}{\textit{Chưa có kết quả GKT nào hoàn thành.}} \\"]

    return "\n".join(
        fit_to_width(
            [
                "% Sinh tự động bằng scripts/aggregate_results.py — không sửa tay.",
                r"\begin{table}[htbp]",
                r"  \centering",
                r"  \caption{RQ2: GKT theo từng loại đồ thị khái niệm. Cột "
                r"\texttt{isolated\_nodes} là \textbf{bắt buộc}: tại một khái niệm không có "
                r"cạnh ra, GKT không nhận thông điệp nào và thoái hóa đúng thành DKT theo "
                r"từng khái niệm, nên một dòng có nhiều nút cô lập phải được đọc là "
                r"``GKT trên phần liên thông cộng DKT trên phần còn lại''. Chỉ những bộ "
                r"thực sự chạy được một tương phản mới có mặt: ASSISTments2017 và Junyi "
                r"không có dòng nào ở đây (xem Mục~\ref{sec:pham-vi-ma-tran}).}",
                r"  \label{tab:rq2-graph}",
                r"  \small",
                r"  \begin{tabular}{lccrrr}",
                r"    \toprule",
                r"    Đồ thị & AUC & ACC & Mật độ $\rho$ & isolated\_nodes & $n$ \\",
                r"    \midrule",
                *lines,
                r"    \bottomrule",
                r"  \end{tabular}",
                r"\end{table}",
                "",
            ]
        )
    )


def rq3_table_latex(
    summary: pd.DataFrame | None = None, evidence: dict[str, float] | None = None
) -> str:
    """RQ3: AKT's components ablated, beside how much evidence each Rasch
    difficulty had to be estimated from.

    ``evidence`` is interactions per question. Without it the table invites the
    wrong conclusion: on assist2009 each question is seen about 19 times against
    155 on statics2011, so a weak Rasch ablation there is at least as likely to
    be a data limit as an architectural one.
    """
    summary = summarise() if summary is None else summary
    akt = summary[summary["model"] == "akt"]
    lines: list[str] = []

    for dataset in DATASET_ORDER:
        rows = akt[akt["dataset"] == dataset]
        if rows.empty:
            continue
        # A dataset with no ablation contributes only its own baseline, which is
        # already in Table 4.1 and carries no delta. Printing that block invites
        # the reader to wonder what happened to the ablations rather than telling
        # them; the caption names the three datasets RQ3 covers instead.
        if rows[rows["tag"].isin(set(ABLATION_LABELS) - {""})].empty:
            continue
        seen = (evidence or {}).get(dataset)
        header = DATASET_LABELS[dataset]
        if seen is not None:
            header += rf" ({vi_number(seen, 1)} lượt/câu hỏi)"
        lines.append(rf"    \multicolumn{{4}}{{l}}{{\textit{{{header}}}}} \\")

        full = rows[rows["tag"] == ""]
        baseline_auc = float(full.iloc[0]["test_auc_mean"]) if not full.empty else None
        for tag in ABLATION_LABELS:
            row = rows[rows["tag"] == tag]
            if row.empty:
                continue
            row = row.iloc[0]
            delta = "--"
            if baseline_auc is not None and tag:
                delta = vi_number(float(row["test_auc_mean"]) - baseline_auc, 4)
            lines.append(
                rf"    \quad {ABLATION_LABELS[tag]} & {_mean_std(row, 'test_auc')} & "
                rf"{delta} & {int(row['n'])} \\"
            )
        lines.append(r"    \addlinespace")

    if not lines:
        lines = [r"    \multicolumn{4}{c}{\textit{Chưa có kết quả ablation nào hoàn thành.}} \\"]

    return "\n".join(
        fit_to_width(
            [
                "% Sinh tự động bằng scripts/aggregate_results.py — không sửa tay.",
                r"\begin{table}[htbp]",
                r"  \centering",
                r"  \caption{RQ3: Ablation từng thành phần của AKT trên ba bộ có đủ "
                r"ngân sách (Junyi không nằm trong RQ3: ba ablation nhân $3\times5$ lượt ở "
                r"$23$ phút mỗi lượt là khoảng $17$ giờ GPU). Cột $\Delta$AUC so với "
                r"AKT đầy đủ; âm nghĩa là bỏ thành phần đó làm mô hình kém đi. Số "
                r"lượt/câu hỏi đi kèm vì độ khó Rasch là tham số \emph{ước lượng từ dữ "
                r"liệu}: ở bộ có ít lượt trên mỗi câu hỏi, một ablation yếu có thể là giới "
                r"hạn dữ liệu chứ không phải giới hạn kiến trúc.}",
                r"  \label{tab:rq3-ablation}",
                r"  \small",
                r"  \begin{tabular}{lccr}",
                r"    \toprule",
                r"    Biến thể & AUC & $\Delta$AUC & $n$ \\",
                r"    \midrule",
                *lines,
                r"    \bottomrule",
                r"  \end{tabular}",
                r"\end{table}",
                "",
            ]
        )
    )


#: Window sizes swept for RQ1. 200 is the main matrix; 50 and 100 are variants.
RQ1_WINDOWS = (50, 100, 200)
#: The RQ1 sweep ran one seed and three folds. The 200-step column must be
#: restricted to the same runs, not taken from the full 3x5 main-matrix cell:
#: otherwise the "gain from a longer window" would be part window and part
#: replication, and the one number the table exists to report would be
#: confounded by the one thing that is easy to keep constant.
RQ1_SEED, RQ1_FOLDS = 42, (0, 1, 2)


def rq1_window_table_latex(runs: pd.DataFrame | None = None) -> str:
    """RQ1: AUC as a function of how much history the model is allowed to read.

    Read down the ``delta`` column, not across the AUC columns. The absolute
    numbers mostly reflect the benchmark; the question RQ1 asks is whether a
    model *uses* extra history, and that is the difference between its 200-step
    and its 50-step score. A model whose delta is near zero is not reading the
    history it is given, whatever its pooled AUC says.

    Every column is the same seed and the same three folds, so a delta is a
    within-run comparison. See ``RQ1_SEED``.
    """
    runs = load_runs() if runs is None else runs
    if runs.empty:
        return _rq1_empty()

    tags = {50: "len50", 100: "len100", 200: ""}
    subset = runs[
        (runs["seed"] == RQ1_SEED)
        & (runs["fold"].isin(RQ1_FOLDS))
        & (runs["tag"].isin(tags.values()))
    ]
    lines: list[str] = []
    for dataset in DATASET_ORDER:
        block: list[str] = []
        # GKT is excluded by the sweep itself (three windows times its cost would
        # dominate the budget), and the caption says so. Filtering here keeps the
        # table honest if a stray GKT window run ever lands on disk.
        for model in (model for model in MODEL_ORDER if model != "gkt"):
            cells = {}
            for window, tag in tags.items():
                match = subset[
                    (subset["model"] == model)
                    & (subset["dataset"] == dataset)
                    & (subset["tag"] == tag)
                ]
                if not match.empty:
                    cells[window] = (float(match["test_auc"].mean()), len(match))
            if len(cells) < len(RQ1_WINDOWS):
                # A partial row cannot carry a delta, which is the whole point.
                continue
            scores = " & ".join(vi_number(cells[w][0], 4) for w in RQ1_WINDOWS)
            delta = cells[200][0] - cells[50][0]
            counts = min(count for _, count in cells.values())
            block.append(
                rf"    \quad {MODEL_LABELS[model]} & {scores} & "
                rf"{vi_number(delta, 4)} & {counts} \\"
            )
        if not block:
            continue
        lines.append(rf"    \multicolumn{{6}}{{l}}{{\textit{{{DATASET_LABELS[dataset]}}}}} \\")
        lines += block
        lines.append(r"    \addlinespace")

    if not lines:
        return _rq1_empty()

    columns = " & ".join(str(window) for window in RQ1_WINDOWS)
    return "\n".join(
        fit_to_width(
            [
                "% Sinh tự động bằng scripts/aggregate_results.py — không sửa tay.",
                r"\begin{table}[htbp]",
                r"  \centering",
                r"  \caption{RQ1: AUC theo độ dài cửa sổ lịch sử (\texttt{max\_seq\_len}). "
                r"Cột $\Delta$ là mức tăng từ $50$ lên $200$ bước, tức phần chất lượng mà mô "
                r"hình \emph{thực sự} lấy được từ lịch sử dài hơn, và đây chính là cột cần đọc, "
                r"không phải giá trị AUC tuyệt đối. Cả ba cột dùng cùng một seed và cùng ba "
                r"fold, nên $\Delta$ là so sánh nội bộ từng lượt chạy. GKT không có trong "
                r"bảng: ba cửa sổ nhân với chi phí của GKT sẽ chiếm trọn ngân sách còn lại.}",
                r"  \label{tab:rq1-window}",
                r"  \small",
                r"  \begin{tabular}{l" + "c" * len(RQ1_WINDOWS) + r"cr}",
                r"    \toprule",
                rf"    Mô hình & {columns} & $\Delta$ & $n$ \\",
                r"    \midrule",
                *lines,
                r"    \bottomrule",
                r"  \end{tabular}",
                r"\end{table}",
                "",
            ]
        )
    )


def _rq1_empty() -> str:
    return "\n".join(
        [
            "% Sinh tự động bằng scripts/aggregate_results.py — không sửa tay.",
            r"\begin{table}[htbp]\centering",
            r"  \caption{RQ1: AUC theo độ dài cửa sổ lịch sử.}",
            r"  \label{tab:rq1-window}",
            r"  \begin{tabular}{l}\toprule",
            r"    \textit{Chưa có lượt chạy nào của phép quét cửa sổ hoàn thành.} \\",
            r"  \bottomrule\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def interactions_per_question(processed_dir: Path | None = None) -> dict[str, float]:
    """How many interactions each question was seen in, per dataset.

    Read from ``meta.json`` so RQ3's caveat cannot drift from the data.
    """
    from src.utils.paths import PROCESSED_DIR

    root = processed_dir or PROCESSED_DIR
    evidence: dict[str, float] = {}
    for dataset in DATASET_ORDER:
        for candidate in (root / dataset, *sorted(root.glob(f"{dataset}_sub*"))):
            meta = candidate / "meta.json"
            if not meta.exists():
                continue
            payload = json.loads(meta.read_text())
            questions = payload.get("n_questions") or 0
            if questions:
                evidence[dataset] = payload["n_interactions"] / questions
            break
    return evidence


# ---------------------------------------------------------------------------
# Significance
# ---------------------------------------------------------------------------
#
# Only DKT-vs-AKT is tested, and that is a consequence of the matrix rather than
# a preference. A paired test needs the same folds on both sides; DKT and AKT
# both ran three seeds x five folds on every dataset, so there are fifteen pairs
# per benchmark, each pair sharing a test split. Every GKT cell ran three folds
# at one seed, which gives three pairs -- too few for the Wilcoxon statistic to
# reach any useful p-value, and with initialisation variance unmeasured on one
# side. Reporting a p-value there would dress a scope decision up as evidence.

#: The comparison the matrix can actually support.
TESTED_PAIR = ("dkt", "akt")
#: Family-wise level for the Holm correction applied across datasets.
ALPHA = 0.05


def paired_comparisons(runs: pd.DataFrame | None = None, column: str = "test_auc") -> pd.DataFrame:
    """DKT vs AKT per dataset, paired on ``(seed, fold)``.

    Pairing matters more than the choice of test. An unpaired comparison would
    carry the variance of *which learners landed in the test split*, which is
    large here (a fold's AUC moves by more than the difference between two
    models on some benchmarks); pairing on the fold removes it, because both
    models saw exactly that split.

    Both a paired t-test and a Wilcoxon signed-rank test are reported. They
    answer the same question under different assumptions -- the t-test assumes
    the differences are roughly normal, Wilcoxon only that they are symmetric --
    and a conclusion that holds under one but not the other is a conclusion to
    state carefully rather than to pick from.

    p-values are Holm-corrected across the datasets in the table: four
    benchmarks tested at 0.05 each would expect one false positive about one
    time in five, and the report makes a claim per benchmark.
    """
    from scipy import stats

    runs = load_runs() if runs is None else runs
    if runs.empty:
        return pd.DataFrame()

    main = runs[runs["tag"] == ""]
    rows = []
    for dataset in DATASET_ORDER:
        frames = {
            model: main[(main["model"] == model) & (main["dataset"] == dataset)].set_index(
                ["seed", "fold"]
            )[column]
            for model in TESTED_PAIR
        }
        shared = frames[TESTED_PAIR[0]].index.intersection(frames[TESTED_PAIR[1]].index)
        if len(shared) < 6:
            # Below this the signed-rank statistic cannot reach 0.05 at all, so a
            # p-value would be arithmetic rather than evidence.
            continue
        first = frames[TESTED_PAIR[0]].loc[shared]
        second = frames[TESTED_PAIR[1]].loc[shared]
        difference = (second - first).to_numpy()
        rows.append(
            {
                "dataset": dataset,
                "n_pairs": len(shared),
                "mean_diff": float(difference.mean()),
                "wins": int((difference > 0).sum()),
                # Cohen's d_z: the mean paired difference in units of its own
                # spread. This is the column that separates "real" from "large":
                # a tiny difference measured precisely is significant and may
                # still be irrelevant, and p alone cannot tell the two apart.
                # Undefined when every pair differs by exactly the same amount:
                # the ratio is then infinite, which is an artefact of zero
                # measured spread rather than an infinitely large effect. Real
                # runs do not produce it; a synthetic fixture does, and an "inf"
                # reaching a table would be worse than an honest dash.
                "effect": (
                    float(difference.mean() / spread)
                    if (spread := float(difference.std(ddof=1))) > 0
                    else float("nan")
                ),
                "t_p": float(stats.ttest_rel(second, first).pvalue),
                "wilcoxon_p": float(stats.wilcoxon(second, first).pvalue),
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        return table

    # Holm-Bonferroni on the larger of the two p-values per dataset, so a claim
    # has to survive both tests and the correction.
    table["worst_p"] = table[["t_p", "wilcoxon_p"]].max(axis=1)
    order = table["worst_p"].rank(method="first").astype(int)
    count = len(table)
    table["holm_p"] = [
        min(1.0, (count - rank + 1) * value)
        for rank, value in zip(order, table["worst_p"], strict=True)
    ]
    # Holm requires monotonicity along the sorted sequence.
    ascending = table.sort_values("worst_p").index
    running = 0.0
    for index in ascending:
        running = max(running, table.at[index, "holm_p"])
        table.at[index, "holm_p"] = running
    table["significant"] = table["holm_p"] < ALPHA
    return table


def significance_table_latex(comparisons: pd.DataFrame | None = None) -> str:
    """Table: is the AKT-over-DKT difference real, per benchmark?"""
    comparisons = paired_comparisons() if comparisons is None else comparisons
    if comparisons.empty:
        rows = [r"    \multicolumn{8}{c}{\textit{Chưa đủ cặp để kiểm định.}} \\"]
    else:
        rows = []
        for _, row in comparisons.iterrows():
            verdict = "có" if row["significant"] else r"\textbf{không}"
            rows.append(
                rf"    {DATASET_LABELS[row['dataset']]} & "
                rf"{vi_number(row['mean_diff'], 4)} & "
                rf"{int(row['wins'])}/{int(row['n_pairs'])} & "
                rf"{'--' if pd.isna(row['effect']) else vi_number(row['effect'], 2)} & "
                rf"{_p_value(row['t_p'])} & {_p_value(row['wilcoxon_p'])} & "
                rf"{_p_value(row['holm_p'])} & {verdict} \\"
            )
    return "\n".join(
        fit_to_width(
            [
                "% Sinh tự động bằng scripts/aggregate_results.py — không sửa tay.",
                r"\begin{table}[htbp]",
                r"  \centering",
                r"  \caption{Kiểm định cặp đôi AKT so với DKT, ghép cặp theo "
                r"$(\text{seed}, \text{fold})$ nên mỗi cặp dùng đúng cùng một tập kiểm "
                r"tra. Cột $\Delta$ là AUC của AKT trừ AUC của DKT. Giá trị $p$ đã hiệu "
                r"chỉnh Holm qua bốn bộ dữ liệu, và lấy giá trị xấu hơn trong hai kiểm "
                r"định, nên một kết luận phải trụ được qua cả hai. Các so sánh có GKT "
                r"không được kiểm định: mỗi ô GKT chỉ có $3$ cặp trên một seed duy nhất "
                r"(Mục~\ref{sec:pham-vi-ma-tran}). $d_z$ là mức chênh trung bình tính theo đơn "
                r"vị độ phân tán của chính nó, và cột này tách \emph{có thật} khỏi "
                r"\emph{lớn}, điều mà giá trị $p$ một mình không làm được.}",
                r"  \label{tab:significance}",
                r"  \small",
                r"  \begin{tabular}{lccccccc}",  # 8 columns; see the header row below
                r"    \toprule",
                r"    Bộ dữ liệu & $\Delta$AUC & AKT thắng & $d_z$ & $p$ (t-test) "
                r"& $p$ (Wilcoxon) & $p$ (Holm) & Ý nghĩa \\",
                r"    \midrule",
                *rows,
                r"    \bottomrule",
                r"  \end{tabular}",
                r"\end{table}",
                "",
            ]
        )
    )


def _p_value(value: float) -> str:
    """Small p-values as a bound, not as a fake-precise decimal."""
    if pd.isna(value):
        return "--"
    if value < 1e-4:
        return r"$<$0,0001"
    return vi_number(value, 4)


# ---------------------------------------------------------------------------
# Appendix tables
# ---------------------------------------------------------------------------


def hyperparameters_table_latex(config_dir: Path | None = None) -> str:
    """Every (model, dataset) pair's resolved hyper-parameters, from the configs.

    Read from ``experiments/configs/`` rather than transcribed, for the same
    reason the result tables are read from ``metrics.json``: a transcribed
    appendix drifts silently, and an appendix that disagrees with the code is
    worse than no appendix.
    """
    from src.utils.config import load_config

    directory = config_dir or CONFIG_DIR
    rows = []
    for model in MODEL_ORDER:
        for dataset in DATASET_ORDER:
            path = directory / f"{model}_{dataset}.yaml"
            if not path.exists():
                continue
            config = load_config(path)
            block = config.get("model", {})
            train = config.get("train", {})
            data = config.get("data", {})
            size = block.get("d_model") or block.get("hidden_size")
            extras = []
            if model == "akt":
                extras.append(f"heads {block.get('n_heads')}")
                extras.append(f"$d_{{ff}}$ {block.get('d_ff')}")
            if model == "gkt":
                extras.append(f"đồ thị {block.get('graph', {}).get('type')}")
            if model == "dkt":
                extras.append(str(block.get("rnn_type", "lstm")).upper())
            rows.append(
                rf"    {MODEL_LABELS[model]} & {DATASET_LABELS[dataset]} & "
                rf"{vi_number(size, 0) if size else '--'} & "
                rf"{vi_number(block.get('dropout', 0), 2)} & "
                rf"{vi_number(train.get('batch_size', 0), 0)} & "
                rf"{vi_number(data.get('max_seq_len', 0), 0)} & "
                rf"{', '.join(extras)} \\"
            )
    return "\n".join(
        fit_to_width(
            [
                "% Sinh tự động bằng scripts/aggregate_results.py — không sửa tay.",
                r"\begin{table}[htbp]",
                r"  \centering",
                r"  \caption{Siêu tham số của từng cặp (mô hình, bộ dữ liệu), đọc trực tiếp "
                r"từ các tệp cấu hình YAML trong \code{experiments/configs/}. Cột ``chiều'' là $d_{model}$ với AKT và "
                r"\code{hidden\_size} với DKT/GKT. Mọi lượt chạy dùng Adam, tốc độ học "
                r"$1\times10^{-3}$, cắt gradient $10{,}0$, dừng sớm theo AUC kiểm định với "
                r"kiên nhẫn $10$.}",
                r"  \label{tab:sieu-tham-so}",
                r"  \small",
                r"  \begin{tabular}{llccccl}",
                r"    \toprule",
                r"    Mô hình & Bộ dữ liệu & Chiều & Dropout & Lô & $L$ & Khác \\",
                r"    \midrule",
                *rows,
                r"    \bottomrule",
                r"  \end{tabular}",
                r"\end{table}",
                "",
            ]
        )
    )


def per_seed_table_latex(runs: pd.DataFrame | None = None) -> str:
    """One row per (model, dataset, variant, seed): mean over that seed's folds.

    The appendix reports this rather than all 306 individual runs because the
    quantity a reader checks here is whether the seeds agree; per-fold rows would
    fill pages without answering that question better.
    """
    runs = load_runs() if runs is None else runs
    if runs.empty:
        return ""
    grouped = (
        runs.groupby(["model", "dataset", "tag", "seed"], dropna=False)
        .agg(
            folds=("fold", "nunique"),
            auc=("test_auc", "mean"),
            acc=("test_acc", "mean"),
            rmse=("test_rmse", "mean"),
        )
        .reset_index()
    )
    order = {model: index for index, model in enumerate(MODEL_ORDER)}
    grouped["_m"] = grouped["model"].map(order)
    grouped = grouped.sort_values(["_m", "dataset", "tag", "seed"])

    rows = []
    for _, row in grouped.iterrows():
        variant = row["tag"] or "---"
        rows.append(
            rf"    {MODEL_LABELS.get(row['model'], row['model'])} & "
            rf"{DATASET_LABELS.get(row['dataset'], row['dataset'])} & "
            rf"\code{{{variant.replace('_', chr(92) + '_')}}} & {int(row['seed'])} & "
            rf"{int(row['folds'])} & {vi_number(row['auc'], 4)} & "
            rf"{vi_number(row['acc'], 4)} & {vi_number(row['rmse'], 4)} \\"
        )
    return "\n".join(
        [
            "% Sinh tự động bằng scripts/aggregate_results.py — không sửa tay.",
            # \footnotesize: bảng 8 cột với nhãn bộ dữ liệu dài tràn lề ~36pt ở cỡ chữ
            # thân bài. Bọc trong nhóm để không rò cỡ chữ ra phần sau phụ lục.
            r"\begingroup\footnotesize",
            r"\begin{longtable}{lllccccc}",
            r"  \caption{Kết quả từng seed, trung bình qua các fold của seed đó. Cột "
            r"``fold'' cho biết seed đó chạy bao nhiêu fold, nên một ô bị cắt giảm hiện ra ở "
            r"đây dưới dạng số fold nhỏ hơn $5$.}\\",
            r"  \label{tab:ket-qua-seed} \\",
            r"  \toprule",
            r"  Mô hình & Bộ dữ liệu & Biến thể & Seed & Fold & AUC & ACC & RMSE \\",
            r"  \midrule",
            r"  \endfirsthead",
            r"  \toprule",
            r"  Mô hình & Bộ dữ liệu & Biến thể & Seed & Fold & AUC & ACC & RMSE \\",
            r"  \midrule",
            r"  \endhead",
            r"  \bottomrule",
            r"  \endfoot",
            *rows,
            r"\end{longtable}",
            r"\endgroup",
            "",
        ]
    )


def export(directory: Path | None = None) -> list[Path]:
    """Write every Chapter 4 table plus the raw runs as CSV."""
    directory = directory or LATEX_TABLES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    summary = summarise()

    written = []
    for name, text in (
        ("main_results.tex", main_results_latex(summary)),
        ("cost_comparison.tex", cost_table_latex(summary)),
        ("rq2_graph.tex", rq2_table_latex(summary)),
        ("rq3_ablation.tex", rq3_table_latex(summary, interactions_per_question())),
        ("rq1_window.tex", rq1_window_table_latex()),
        ("significance.tex", significance_table_latex()),
        ("hyperparameters_full.tex", hyperparameters_table_latex()),
        ("all_runs.tex", per_seed_table_latex()),
    ):
        path = directory / name
        path.write_text(text, encoding="utf-8")
        written.append(path)

    runs_path = RESULTS_DIR / "all_runs.csv"
    load_runs().to_csv(runs_path, index=False)
    written.append(runs_path)
    return written
