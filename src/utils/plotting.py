"""Shared Matplotlib/Seaborn style so every figure in the report matches.

Figures are written as both PDF (vector, for LaTeX) and PNG (for notebooks and
quick review) by :func:`savefig`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.paths import FIGURES_DIR

MODEL_COLORS = {
    "dkt": "#4C72B0",
    "gkt": "#DD8452",
    "akt": "#55A868",
}


def use_report_style() -> None:
    """Apply the publication style used for every figure in the report."""
    sns.set_theme(context="paper", style="whitegrid", font_scale=1.1)
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,  # embed TrueType so LaTeX/print keeps text selectable
            "ps.fonttype": 42,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "legend.frameon": False,
        }
    )


def savefig(fig: plt.Figure, name: str, out_dir: Path | None = None) -> list[Path]:
    """Save ``fig`` as PDF and PNG under ``reports/figures`` and return the paths."""
    out_dir = out_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in ("pdf", "png"):
        path = out_dir / f"{name}.{suffix}"
        fig.savefig(path)
        written.append(path)
    return written
