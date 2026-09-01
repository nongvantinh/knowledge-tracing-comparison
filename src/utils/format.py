"""Number formatting shared by everything that writes a table into the report.

Vietnamese convention swaps the two separators relative to Python's default:
``1.234,56`` rather than ``1,234.56``. It lives here, in one place, because two
copies of a swap like this drift the moment one of them is fixed -- and the
symptom is a report where Table 3.1 and Table 4.1 disagree about what a comma
means.
"""

from __future__ import annotations

import math

_SWAP = str.maketrans({",": ".", ".": ","})
"""Single-pass translation, so the two separators cannot collide mid-swap."""


def vi_number(value: float, decimals: int = 0, *, missing: str = "--") -> str:
    """Format ``value`` Vietnamese-style: ``.`` groups thousands, ``,`` is decimal.

    Args:
        value: The number. ``NaN`` and infinities render as ``missing``.
        decimals: Digits after the decimal comma.
        missing: What to print when there is no number to print.
    """
    if value is None or not math.isfinite(float(value)):
        return missing
    return f"{float(value):,.{decimals}f}".translate(_SWAP)


def fit_to_width(lines: list[str]) -> list[str]:
    """Wrap a ``tabular`` block so it can never overflow the text width.

    Generated tables grow a column whenever a new measurement becomes worth
    reporting, and a table that has silently grown past the margin is a defect a
    reader sees before anything else. ``\\resizebox`` scales the block to
    ``\\textwidth`` -- shrinking it slightly relative to body text when it is
    wide, and leaving it untouched when it already fits, since the ratio is then
    below 1 only by rounding.

    Takes the list of lines that make up the table body and returns it with the
    wrapper added around the first ``\\begin{tabular}`` .. ``\\end{tabular}``
    pair. Lines outside that pair -- caption, label, footnote -- are left alone,
    because scaling a caption would make it disagree with surrounding text.
    """
    try:
        start = next(i for i, line in enumerate(lines) if r"\begin{tabular}" in line)
        end = next(i for i, line in enumerate(lines) if r"\end{tabular}" in line)
    except StopIteration:
        return lines
    return [
        *lines[:start],
        r"  \resizebox{\textwidth}{!}{%",
        *lines[start : end + 1],
        r"  }",
        *lines[end + 1 :],
    ]
