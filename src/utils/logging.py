"""Console and file logging for training runs.

A run writes to two places: the console, where a human watches, and
``experiments/logs/<run>.log``, which is the record consulted when a number in
the report looks wrong months later. Both come from one call to
:func:`setup_logging` so a run can never be logged to only one of them.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from src.utils.paths import LOG_DIR

CONSOLE_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
FILE_FORMAT = "%(asctime)s %(levelname)-7s %(name)s [%(filename)s:%(lineno)d]: %(message)s"
DATE_FORMAT = "%H:%M:%S"


def setup_logging(
    level: str | int = "INFO",
    *,
    log_file: Path | None = None,
    run_name: str | None = None,
) -> Path | None:
    """Configure the root logger for a run.

    Args:
        level: Console threshold. The file handler always records ``DEBUG``,
            because the detail is only worth having when something went wrong
            and by then the run is over.
        log_file: Explicit destination. Ignored when ``run_name`` is given.
        run_name: Write to ``experiments/logs/<run_name>.log``.

    Returns:
        The log file path, or ``None`` when logging only to the console.
    """
    if run_name and log_file is None:
        log_file = LOG_DIR / f"{run_name}.log"

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    # Replace our own handlers only; re-running in a notebook must not stack
    # duplicate console lines on every call.
    for handler in list(root.handlers):
        if getattr(handler, "_ktc_owned", False):
            root.removeHandler(handler)
            handler.close()

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(level)
    console.setFormatter(logging.Formatter(CONSOLE_FORMAT, DATE_FORMAT))
    console._ktc_owned = True  # type: ignore[attr-defined]
    root.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(FILE_FORMAT, DATE_FORMAT))
        file_handler._ktc_owned = True  # type: ignore[attr-defined]
        root.addHandler(file_handler)

    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    return log_file
