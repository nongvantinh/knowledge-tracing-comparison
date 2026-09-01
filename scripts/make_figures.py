"""Generate Chapter 4's figures from ``experiments/results/``.

Same rule as the tables: **every number comes from a result file**. Nothing here
takes a value from a note, so re-running this script is the only way a figure can
change, and a figure cannot describe a run that did not happen.

Each figure exists to carry one claim that a table carries less well:

* ``fig_main_auc``      -- the gap between models is not constant across
                           benchmarks, which a column of numbers understates.
* ``fig_cost_tradeoff`` -- quality against time on a log axis, where GKT's
                           position is the finding.
* ``fig_cost_axes``     -- the three cost axes rank the models *differently*;
                           the rank reversal is the point and it is visual.
* ``fig_rq1_window``    -- slope, not level: how much each model gains from a
                           longer history.
* ``fig_rq1_position``  -- decay across position bands, with the band sizes
                           shown because the bands hold different learners.
* ``fig_rq2_density``   -- a ten-fold change in graph density moving nothing.
* ``fig_rq3_ablation``  -- signed contribution of each AKT component, including
                           the one whose removal *helps*.

Examples:
    uv run python scripts/make_figures.py
    uv run python scripts/make_figures.py --only rq3
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.results import (
    DATASET_LABELS,
    DATASET_ORDER,
    MODEL_LABELS,
    MODEL_ORDER,
    load_runs,
    summarise,
)
from src.utils.paths import RESULTS_DIR
from src.utils.plotting import MODEL_COLORS, savefig, use_report_style

#: Window sizes and their tags, mirroring run_experiment_matrix.rq1_variants.
WINDOWS = ((50, "len50"), (100, "len100"), (200, ""))
#: The RQ1 sweep ran one seed and three folds; the 200 column must match it.
RQ1_SEED, RQ1_FOLDS = 42, (0, 1, 2)
ABLATIONS = {
    "no_rasch": "Bỏ nhúng Rasch",
    "plain_attention": "Bỏ suy giảm k/c",
    "positional_decay": "Bỏ ngữ cảnh",
}
BANDS = (("early_auc", "1–20"), ("mid_auc", "21–100"), ("late_auc", "101–200"))


def _main_cells(summary: pd.DataFrame) -> pd.DataFrame:
    return summary[summary["tag"] == ""]


def _annotate_reduced(axis: plt.Axes, text: str = "* ô có ít lần chạy hơn 3×5") -> None:
    axis.text(
        0.99, -0.16, text, transform=axis.transAxes, ha="right", va="top", fontsize=7, alpha=0.75
    )


def figure_main_auc(summary: pd.DataFrame) -> None:
    """AUC and ACC per model per dataset, each against *its own* baseline.

    Two panels, not one, because the two metrics have different baselines and
    putting one baseline on the other's axis is simply wrong. A random model
    scores AUC 0.5 regardless of label balance; a constant "always correct"
    predictor scores ACC equal to the majority-class rate, which runs from 0.37
    on assist2017 to 0.83 on Junyi. Drawing the majority rate on the AUC axis
    would make Junyi's models look worse than a constant when they are not --
    the mistake this figure exists to make impossible.
    """
    cells = _main_cells(summary)
    figure, panels = plt.subplots(1, 2, figsize=(12.5, 4.4))
    width, positions = 0.26, np.arange(len(DATASET_ORDER))

    specs = (
        (panels[0], "test_auc", "AUC", "Ngưỡng ngẫu nhiên = 0,50"),
        (panels[1], "test_acc", "ACC", "Đoán luôn đa số"),
    )
    for panel, column, title, baseline_label in specs:
        for index, model in enumerate(MODEL_ORDER):
            heights, errors, marks = [], [], []
            for dataset in DATASET_ORDER:
                row = cells[(cells["model"] == model) & (cells["dataset"] == dataset)]
                if row.empty:
                    heights.append(np.nan), errors.append(0.0), marks.append("")
                    continue
                row = row.iloc[0]
                heights.append(float(row[f"{column}_mean"]))
                deviation = row[f"{column}_std"]
                errors.append(0.0 if pd.isna(deviation) else float(deviation))
                marks.append("*" if int(row["n"]) < 15 else "")
            bars = panel.bar(
                positions + (index - 1) * width,
                heights,
                width,
                yerr=errors,
                capsize=3,
                label=MODEL_LABELS[model],
                color=MODEL_COLORS[model],
                edgecolor="white",
            )
            for bar, mark, height in zip(bars, marks, heights, strict=True):
                if mark:
                    panel.text(
                        bar.get_x() + bar.get_width() / 2,
                        height + 0.012,
                        mark,
                        ha="center",
                        fontsize=11,
                    )
                if np.isnan(height):
                    panel.text(
                        bar.get_x() + bar.get_width() / 2,
                        0.575,
                        "không\nchạy",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        color="#777",
                    )

        # Each panel gets the baseline that belongs to its own metric.
        for index, dataset in enumerate(DATASET_ORDER):
            row = cells[cells["dataset"] == dataset]
            if row.empty:
                continue
            level = 0.5 if column == "test_auc" else float(row.iloc[0]["baseline_mean"])
            panel.hlines(level, index - 0.45, index + 0.45, colors="#444", linestyles=":", lw=1.5)
        panel.set_xticks(positions)
        panel.set_xticklabels(
            [DATASET_LABELS[dataset].split()[0] for dataset in DATASET_ORDER],
            fontsize=8,
            rotation=15,
        )
        panel.set_ylabel(title)
        panel.set_ylim(0.45, 0.92)
        panel.set_title(f"{title}, đường chấm: {baseline_label}", fontsize=9.5)

    # Figure-level legend below the panels: inside the axes it lands on the
    # baseline reference line, which is the one annotation that must stay legible.
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.08))
    _annotate_reduced(panels[1], "* ô có ít lần chạy hơn 3×5")
    figure.suptitle("Chất lượng dự đoán, mỗi thước đo cạnh mức cơ sở của chính nó", y=1.02)
    savefig(figure, "fig_main_auc")
    plt.close(figure)


def figure_cost_tradeoff(summary: pd.DataFrame) -> None:
    """AUC against seconds per epoch, one panel per benchmark, log time axis.

    A log axis is not decoration here: GKT is one to two orders of magnitude
    slower, so on a linear axis every other model collapses onto the origin and
    the figure would show only that GKT is slow, not what it buys.
    """
    cells = _main_cells(summary)
    figure, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(12, 3.4), sharey=False)
    for axis, dataset in zip(axes, DATASET_ORDER, strict=True):
        for model in MODEL_ORDER:
            row = cells[(cells["model"] == model) & (cells["dataset"] == dataset)]
            if row.empty or pd.isna(row.iloc[0]["seconds_per_epoch_mean"]):
                continue
            row = row.iloc[0]
            axis.scatter(
                float(row["seconds_per_epoch_mean"]),
                float(row["test_auc_mean"]),
                s=110,
                color=MODEL_COLORS[model],
                edgecolor="white",
                zorder=3,
                label=MODEL_LABELS[model],
            )
            axis.annotate(
                MODEL_LABELS[model] + ("*" if int(row["n"]) < 15 else ""),
                (float(row["seconds_per_epoch_mean"]), float(row["test_auc_mean"])),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=8,
            )
        axis.set_xscale("log")
        axis.set_title(DATASET_LABELS[dataset], fontsize=9)
        axis.set_xlabel("Giây/epoch (log)")
    axes[0].set_ylabel("AUC")
    figure.suptitle("Đánh đổi chất lượng và thời gian huấn luyện", y=1.04)
    savefig(figure, "fig_cost_tradeoff")
    plt.close(figure)


def figure_cost_axes(summary: pd.DataFrame) -> None:
    """The three cost axes, each normalised to the cheapest model on that axis.

    Plotted as a ratio rather than an absolute, because the claim is about
    *order*: the model that is smallest is not the model that is fastest.
    """
    cells = _main_cells(summary)
    axes_spec = (
        ("n_parameters", "Số tham số"),
        ("seconds_per_epoch_mean", "Giây/epoch"),
        ("peak_memory_mib_mean", "Đỉnh VRAM"),
    )
    figure, panels = plt.subplots(1, len(axes_spec), figsize=(11, 3.6))
    for panel, (column, title) in zip(panels, axes_spec, strict=True):
        width, positions = 0.26, np.arange(len(DATASET_ORDER))
        for index, model in enumerate(MODEL_ORDER):
            ratios = []
            for dataset in DATASET_ORDER:
                block = cells[cells["dataset"] == dataset]
                row = block[block["model"] == model]
                if row.empty or block[column].dropna().empty:
                    ratios.append(np.nan)
                    continue
                cheapest = float(block[column].dropna().min())
                value = row.iloc[0][column]
                ratios.append(np.nan if pd.isna(value) else float(value) / cheapest)
            panel.bar(
                positions + (index - 1) * width,
                ratios,
                width,
                label=MODEL_LABELS[model],
                color=MODEL_COLORS[model],
                edgecolor="white",
            )
        panel.set_yscale("log")
        panel.set_title(title, fontsize=10)
        panel.set_xticks(positions)
        panel.set_xticklabels(
            [DATASET_LABELS[dataset].split()[0] for dataset in DATASET_ORDER],
            fontsize=7,
            rotation=20,
        )
        panel.axhline(1.0, color="#444", lw=0.8, ls=":")
    panels[0].set_ylabel("Lần, so với mô hình rẻ nhất")
    panels[0].legend(ncols=3, fontsize=8, loc="upper left")
    figure.suptitle("Ba trục chi phí xếp hạng ba mô hình khác nhau", y=1.03)
    savefig(figure, "fig_cost_axes")
    plt.close(figure)


def figure_rq1_window(runs: pd.DataFrame) -> None:
    """AUC against the history window, same seed and folds in every column."""
    subset = runs[(runs["seed"] == RQ1_SEED) & (runs["fold"].isin(RQ1_FOLDS))]
    datasets = [d for d in DATASET_ORDER if d != "assist2017"]
    figure, axes = plt.subplots(1, len(datasets), figsize=(10, 3.4), sharey=False)
    for axis, dataset in zip(axes, datasets, strict=True):
        for model in ("dkt", "akt"):
            xs, ys = [], []
            for window, tag in WINDOWS:
                match = subset[
                    (subset["model"] == model)
                    & (subset["dataset"] == dataset)
                    & (subset["tag"] == tag)
                ]
                if match.empty:
                    continue
                xs.append(window), ys.append(float(match["test_auc"].mean()))
            if len(xs) < len(WINDOWS):
                continue
            axis.plot(xs, ys, "o-", color=MODEL_COLORS[model], label=MODEL_LABELS[model], lw=2)
            axis.annotate(
                f"Δ={ys[-1] - ys[0]:+.4f}".replace(".", ","),
                (xs[-1], ys[-1]),
                textcoords="offset points",
                xytext=(-4, 8),
                ha="right",
                fontsize=8,
                color=MODEL_COLORS[model],
            )
        axis.set_xticks([window for window, _ in WINDOWS])
        axis.set_title(DATASET_LABELS[dataset], fontsize=9)
        axis.set_xlabel("max_seq_len")
    axes[0].set_ylabel("AUC")
    axes[0].legend(fontsize=8)
    figure.suptitle("RQ1 --- phần chất lượng lấy được từ lịch sử dài hơn", y=1.04)
    savefig(figure, "fig_rq1_window")
    plt.close(figure)


def figure_rq1_position() -> None:
    """AUC by position band, from the re-scored checkpoints.

    Band sizes are printed under each panel: the last band holds only learners
    whose history reached 100 steps, so a drop can be decay or selection, and the
    reader needs the count to tell which reading is even available.
    """
    source = RESULTS_DIR / "rq1_by_position.csv"
    if not source.exists():
        print(f"[skip] {source.name} missing; run scripts/analyse_rq1.py first")
        return
    frame = pd.read_csv(source)
    frame = frame[frame["tag"].fillna("") == ""]
    figure, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(12, 3.6), sharey=False)
    for axis, dataset in zip(axes, DATASET_ORDER, strict=True):
        block = frame[frame["dataset"] == dataset]
        for model in MODEL_ORDER:
            rows = block[block["model"] == model]
            if rows.empty:
                continue
            values = [rows[column].mean() for column, _ in BANDS]
            if any(pd.isna(value) for value in values):
                continue
            axis.plot(
                range(len(BANDS)),
                values,
                "o-",
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
                lw=2,
            )
        axis.set_xticks(range(len(BANDS)))
        axis.set_xticklabels([label for _, label in BANDS], fontsize=8)
        axis.set_title(DATASET_LABELS[dataset], fontsize=9)
        axis.set_xlabel("Vị trí bước")
        late = block["late_n"].mean()
        if not pd.isna(late):
            axis.text(
                0.5,
                -0.34,
                f"n dải cuối ≈ {late:,.0f}".replace(",", "."),
                transform=axis.transAxes,
                ha="center",
                fontsize=7,
                alpha=0.8,
            )
    axes[0].set_ylabel("AUC")
    axes[0].legend(fontsize=8)
    figure.suptitle("RQ1 --- AUC theo vị trí bước trong chuỗi", y=1.04)
    savefig(figure, "fig_rq1_position")
    plt.close(figure)


def figure_rq2_density(summary: pd.DataFrame) -> None:
    """AUC against graph density. The claim is the flatness of these lines."""
    gkt = summary[summary["model"] == "gkt"]
    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    plotted = False
    for dataset in DATASET_ORDER:
        rows = gkt[gkt["dataset"] == dataset].dropna(subset=["graph_density"])
        if len(rows) < 2:
            continue
        rows = rows.sort_values("graph_density")
        axis.plot(
            rows["graph_density"],
            rows["test_auc_mean"],
            "o-",
            lw=2,
            label=DATASET_LABELS[dataset],
        )
        for _, row in rows.iterrows():
            axis.annotate(
                row["tag"] or "transition",
                (row["graph_density"], row["test_auc_mean"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7,
            )
        plotted = True
    if not plotted:
        plt.close(figure)
        print("[skip] fig_rq2_density: no dataset has two graph variants")
        return
    axis.set_xlabel(r"Mật độ đồ thị $\rho = |E| / |V|^2$")
    axis.set_ylabel("AUC")
    axis.set_title("RQ2 --- mật độ đồ thị đổi mười lần, AUC gần như không đổi")
    axis.legend(fontsize=8)
    _annotate_reduced(axis, "mọi ô GKT: 1 seed × 3 fold")
    savefig(figure, "fig_rq2_density")
    plt.close(figure)


def figure_rq3_ablation(summary: pd.DataFrame) -> None:
    """Signed change in AUC when each AKT component is removed.

    Signed, and with zero drawn, because one of the three ablations *improves*
    the model on one benchmark -- a bar chart of magnitudes would hide the single
    most interesting result in the chapter.
    """
    akt = summary[summary["model"] == "akt"]
    datasets = [
        dataset
        for dataset in DATASET_ORDER
        if not akt[(akt["dataset"] == dataset) & (akt["tag"].isin(ABLATIONS))].empty
    ]
    if not datasets:
        print("[skip] fig_rq3_ablation: no ablation finished")
        return
    figure, axis = plt.subplots(figsize=(8.4, 4.2))
    width, positions = 0.26, np.arange(len(datasets))
    palette = ("#C44E52", "#8172B3", "#937860")
    for index, (tag, label) in enumerate(ABLATIONS.items()):
        deltas = []
        for dataset in datasets:
            block = akt[akt["dataset"] == dataset]
            full = block[block["tag"] == ""]
            variant = block[block["tag"] == tag]
            if full.empty or variant.empty:
                deltas.append(np.nan)
                continue
            deltas.append(
                float(variant.iloc[0]["test_auc_mean"]) - float(full.iloc[0]["test_auc_mean"])
            )
        axis.bar(
            positions + (index - 1) * width,
            deltas,
            width,
            label=label,
            color=palette[index],
            edgecolor="white",
        )
    axis.axhline(0.0, color="#222", lw=1.0)
    axis.set_xticks(positions)
    axis.set_xticklabels([DATASET_LABELS[dataset] for dataset in datasets], fontsize=9)
    axis.set_ylabel("ΔAUC khi bỏ thành phần")
    axis.set_title("RQ3 --- âm nghĩa là thành phần đó có ích; dương nghĩa là nó gây hại")
    axis.legend(fontsize=8)
    savefig(figure, "fig_rq3_ablation")
    plt.close(figure)


FIGURES = {
    "main": lambda runs, summary: figure_main_auc(summary),
    "tradeoff": lambda runs, summary: figure_cost_tradeoff(summary),
    "axes": lambda runs, summary: figure_cost_axes(summary),
    "rq1_window": lambda runs, summary: figure_rq1_window(runs),
    "rq1_position": lambda runs, summary: figure_rq1_position(),
    "rq2": lambda runs, summary: figure_rq2_density(summary),
    "rq3": lambda runs, summary: figure_rq3_ablation(summary),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help=f"One of: {', '.join(FIGURES)}")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.only and args.only not in FIGURES:
        print(f"[fail] unknown figure {args.only!r}; known: {', '.join(FIGURES)}")
        return 2

    use_report_style()
    runs = load_runs()
    if runs.empty:
        print("[fail] no finished run found")
        return 1
    summary = summarise(runs)

    for name, build in FIGURES.items():
        if args.only and name != args.only:
            continue
        build(runs, summary)
        print(f"[ok]   fig_{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
