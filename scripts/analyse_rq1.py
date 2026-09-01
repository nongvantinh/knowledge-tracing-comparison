"""RQ1: how model quality depends on where in the sequence a step sits.

This is the half of RQ1 that needs no new training. It reloads each finished
run's best checkpoint, re-scores the test split, and slices the metrics by
position within the learner's history. The claim under test is specific: DKT
compresses everything into one recurrent state and should decay at late
positions, while AKT keeps every past interaction and should not.

Pooled AUC cannot show that. A model that is excellent for twenty steps and
useless after two hundred scores the same as one that is uniformly mediocre,
because most steps in most benchmarks are early ones.

The window sweep -- the same models retrained at ``max_seq_len`` 50 and 100 --
is the other half, and is run by ``scripts/run_experiment_matrix.py --variants
rq1`` because it does need training.

Examples:
    uv run python scripts/analyse_rq1.py
    uv run python scripts/analyse_rq1.py --filter dataset=statics2011
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import torch

from src.analysis.results import RUN_NAME
from src.data.dataset import build_bundle, build_loader
from src.data.graph_builder import graph_for_config
from src.evaluation.metrics import accuracy_by_position
from src.models.registry import build_from_config
from src.training.loss import shift_for_next_step
from src.utils.config import load_config
from src.utils.paths import LATEX_TABLES_DIR, PROCESSED_DIR, RESULTS_DIR
from src.utils.seed import seed_everything
from src.utils.torch_env import check_cudnn_rnn, disable_cudnn

logger = logging.getLogger(__name__)

BANDS = (("early", 0, 20), ("mid", 20, 100), ("late", 100, 200))
"""Position bands. The boundaries follow the benchmarks rather than round
numbers: assist2009's median true sequence is 26 steps, so almost every learner
reaches ``early``, while ``late`` exists mainly on statics2011 and assist2017."""

BAND_LABELS = {"early": "Bước 1--20", "mid": "Bước 21--100", "late": "Bước 101--200"}

#: Table width: the model name, one column per band, the mid-to-late delta and
#: the last band's interaction count. Derived rather than written out, because
#: the previous hard-coded ``{lcccc}`` outlived a change in the number of bands
#: and left an empty column in every row.
_COLUMNS = len(BANDS) + 3


@torch.no_grad()
def score_run(directory: Path, *, device: str = "cuda") -> dict[str, object] | None:
    """Re-score one finished run's test split, sliced by position."""
    match = RUN_NAME.match(directory.name)
    checkpoint = directory / "best.pt"
    if match is None or not checkpoint.exists():
        return None

    config = load_config(directory / "config.yaml")
    seed_everything(int(config.get("experiment.seed", 42)))
    processed = PROCESSED_DIR / str(config.get("data.processed_name", config.dataset))
    bundle = build_bundle(
        config.dataset,
        fold=int(match["fold"]),
        processed_dir=processed,
        max_seq_len=int(config.get("data.max_seq_len", 200)),
    )

    extras = {}
    if config.get("model.graph"):
        extras["adjacency"] = graph_for_config(config, processed)
    model = build_from_config(
        config, n_concepts=bundle.n_concepts, n_questions=bundle.n_questions, extras=extras
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()

    loader = build_loader(bundle.test, batch_size=int(config["train.batch_size"]), num_workers=0)
    predictions, targets, masks = [], [], []
    for batch in loader:
        batch = batch.to(device)
        output = model(batch.concepts, batch.responses, batch.questions, batch.mask)
        # Padded to the full window so every batch's position axis lines up:
        # band boundaries are absolute positions in the learner's history.
        shifted, target, keep = shift_for_next_step(output, batch.responses, batch.mask)
        predictions.append(shifted.cpu())
        targets.append(target.cpu())
        masks.append(keep.cpu())

    width = max(tensor.shape[1] for tensor in predictions)
    stack = [
        torch.cat([torch.nn.functional.pad(t, (0, width - t.shape[1])) for t in tensors])
        for tensors in (predictions, targets, masks)
    ]
    bands = accuracy_by_position(stack[0], stack[1], stack[2].bool(), bands=BANDS)

    row: dict[str, object] = {
        "run": directory.name,
        "model": match["model"],
        "dataset": match["dataset"],
        "tag": match["tag"] or "",
        "seed": int(match["seed"]),
        "fold": int(match["fold"]),
    }
    for name, metrics in bands.items():
        row[f"{name}_auc"] = metrics.auc
        row[f"{name}_acc"] = metrics.acc
        row[f"{name}_n"] = metrics.n_interactions
    return row


def summarise_positions(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean AUC and mean band size per (model, dataset, tag).

    The ``_n`` columns are aggregated too, not only the AUCs: the last band holds
    a different population of learners on every benchmark, and a table that
    reports its AUC without its size invites a conclusion drawn from a handful of
    interactions.
    """
    columns = [f"{band}_{suffix}" for band, _, _ in BANDS for suffix in ("auc", "n")]
    present = [column for column in columns if column in frame]
    return frame.groupby(["model", "dataset", "tag"], dropna=False)[present].mean().reset_index()


def rq1_table_latex(summary: pd.DataFrame) -> str:
    """AUC per position band, per model and dataset."""
    from src.analysis.results import DATASET_LABELS, DATASET_ORDER, MODEL_LABELS, MODEL_ORDER
    from src.utils.format import vi_number

    # Main-matrix runs only. The window-sweep variants were trained at
    # max_seq_len 50 and 100, so they have no 101--200 band at all -- mixing them
    # in here silently replaced a model's row with a variant's and blanked the
    # very column the table exists to show. Selecting on the model alone is what
    # made that possible.
    summary = summary[summary["tag"].fillna("") == ""]
    lines: list[str] = []
    for dataset in DATASET_ORDER:
        rows = summary[summary["dataset"] == dataset]
        if rows.empty:
            continue
        lines.append(
            rf"    \multicolumn{{{_COLUMNS}}}{{l}}{{\textit{{{DATASET_LABELS[dataset]}}}}} \\"
        )
        for model in MODEL_ORDER:
            row = rows[rows["model"] == model]
            if row.empty:
                continue
            row = row.iloc[0]
            cells = [
                vi_number(row[f"{band}_auc"], 4) if pd.notna(row.get(f"{band}_auc")) else "--"
                for band, _, _ in BANDS
            ]
            # The quantity RQ1 actually turns on is the drop from the middle band
            # to the last one -- the memory decay DKT is predicted to show and
            # AKT is predicted to avoid. Absolute AUC per band is dominated by
            # the benchmark, so a reader comparing bands across rows would be
            # comparing benchmarks. Print the delta rather than leave it to
            # mental arithmetic.
            mid, late = row.get("mid_auc"), row.get("late_auc")
            drop = "--" if pd.isna(mid) or pd.isna(late) else vi_number(late - mid, 4)
            # Interactions in the last band, because that band is a different
            # population of learners on every benchmark -- only those whose
            # history reached 100 steps -- and a thin band deserves visible doubt.
            seen = row.get("late_n")
            count = "--" if pd.isna(seen) else vi_number(seen, 0)
            cells += [drop, count]
            lines.append(rf"    \quad {MODEL_LABELS[model]} & " + " & ".join(cells) + r" \\")
        lines.append(r"    \addlinespace")

    if not lines:
        lines = [
            rf"    \multicolumn{{{_COLUMNS}}}{{c}}"
            r"{\textit{Chưa có checkpoint nào để chấm lại.}} \\"
        ]

    return "\n".join(
        [
            "% Sinh tự động bằng scripts/analyse_rq1.py — không sửa tay.",
            r"\begin{table}[htbp]",
            r"  \centering",
            r"  \caption{RQ1: AUC theo vị trí bước trong chuỗi, chấm lại từ "
            r"checkpoint tốt nhất của mỗi lần chạy. AUC gộp không thể hiện được điều "
            r"này: phần lớn bước trong phần lớn bộ dữ liệu là bước đầu chuỗi, nên một "
            r"mô hình tốt ở 20 bước đầu và vô dụng sau 200 bước vẫn có AUC gộp đẹp. "
            r"Cột $\Delta$ là đại lượng cần đọc. \textbf{Cảnh báo diễn giải:} ba dải "
            r"không chứa cùng một nhóm học sinh, bởi dải cuối chỉ gồm những học sinh có "
            r"lịch sử đạt tới $100$ bước, nên một mức sụt vừa có thể là mô hình suy "
            r"giảm, vừa có thể là nhóm học sinh chuỗi dài vốn khó đoán hơn. Cột $n$ cho "
            r"biết dải cuối dày hay mỏng.}",
            r"  \label{tab:rq1-position}",
            r"  \small",
            r"  \begin{tabular}{l" + "c" * (_COLUMNS - 2) + r"r}",
            r"    \toprule",
            r"    Mô hình & "
            + " & ".join(BAND_LABELS[band] for band, _, _ in BANDS)
            + r" & $\Delta$(cuối$-$giữa) & $n$ dải cuối \\",
            r"    \midrule",
            *lines,
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help=(
            "Rebuild the table from experiments/results/rq1_by_position.csv "
            "instead of re-scoring. Re-scoring every checkpoint costs hours of "
            "GPU, and a change to the table's layout does not need any of it."
        ),
    )
    parser.add_argument("--device", default="cuda", help="Device for re-scoring (default cuda).")
    parser.add_argument(
        "--filter",
        help="Restrict to runs whose name contains this substring, e.g. 'statics2011'.",
    )
    parser.add_argument(
        "--print", dest="print_only", action="store_true", help="Print, write no file."
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    # Re-scoring is inference on a test split, so turning cuDNN off when it is
    # misconfigured costs seconds and changes no number -- far better than
    # skipping every recurrent model and reporting an RQ1 table with no DKT row.
    if args.from_csv:
        source = RESULTS_DIR / "rq1_by_position.csv"
        if not source.exists():
            print(f"[fail] {source} does not exist; run without --from-csv first")
            return 1
        frame = pd.read_csv(source)
        summary = summarise_positions(frame)
        table = rq1_table_latex(summary)
        if args.print_only:
            print(table)
            return 0
        path = LATEX_TABLES_DIR / "rq1_position.tex"
        path.write_text(table, encoding="utf-8")
        print(f"[ok]   rebuilt from {len(frame)} scored run(s) -> {path}")
        return 0

    if check_cudnn_rnn(args.device) is not None:
        disable_cudnn()
        print("[warn] cuDNN unusable for recurrent layers; re-scoring without it")

    directories = [
        directory
        for directory in sorted(RESULTS_DIR.glob("*_seed*_fold*"))
        if not directory.name.endswith("_smoke")
        and (args.filter is None or args.filter in directory.name)
    ]
    rows = []
    for directory in directories:
        try:
            row = score_run(directory, device=args.device)
        except (RuntimeError, FileNotFoundError, KeyError) as error:
            print(f"[warn] {directory.name}: {error}")
            continue
        if row is not None:
            rows.append(row)
            print(f"[ok]   {directory.name}", flush=True)

    if not rows:
        print("[fail] no run with a saved checkpoint matched")
        return 1

    frame = pd.DataFrame(rows)
    summary = summarise_positions(frame)
    table = rq1_table_latex(summary)
    if args.print_only:
        print(table)
        return 0

    (RESULTS_DIR / "rq1_by_position.csv").write_text(frame.to_csv(index=False), encoding="utf-8")
    path = LATEX_TABLES_DIR / "rq1_position.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(table, encoding="utf-8")
    print(f"\n[ok]   {len(frame)} run(s) re-scored")
    print(summary.to_string(index=False))
    print(f"[ok]   {path}")
    print(f"[ok]   {RESULTS_DIR / 'rq1_by_position.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
