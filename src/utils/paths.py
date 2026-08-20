"""Canonical project paths.

Resolved from this file's location rather than the working directory, so that
notebooks, scripts and tests all agree on where things live.
"""

from __future__ import annotations

from pathlib import Path

# src/utils/paths.py -> src/utils -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
CONFIG_DIR = EXPERIMENTS_DIR / "configs"
LOG_DIR = EXPERIMENTS_DIR / "logs"
CHECKPOINT_DIR = EXPERIMENTS_DIR / "checkpoints"
RESULTS_DIR = EXPERIMENTS_DIR / "results"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LATEX_DIR = REPORTS_DIR / "latex"
LATEX_TABLES_DIR = LATEX_DIR / "tables"

__all__ = [
    "CHECKPOINT_DIR",
    "CONFIG_DIR",
    "DATA_DIR",
    "EXPERIMENTS_DIR",
    "FIGURES_DIR",
    "LATEX_DIR",
    "LATEX_TABLES_DIR",
    "LOG_DIR",
    "PROCESSED_DIR",
    "PROJECT_ROOT",
    "RAW_DIR",
    "REPORTS_DIR",
    "RESULTS_DIR",
]


def ensure_dirs() -> None:
    """Create the directories that experiment runs write into."""
    for path in (RAW_DIR, PROCESSED_DIR, LOG_DIR, CHECKPOINT_DIR, RESULTS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
