"""Pre-flight checks on the PyTorch runtime.

Recurrent models reach cuDNN lazily, on the first LSTM call inside the first
training step. When the runtime is misconfigured the failure therefore surfaces
minutes into a run, as a stack trace deep inside ``torch.backends.cudnn`` that
says nothing about how to fix it. :func:`check_cudnn_rnn` runs the same code
path on a two-element tensor before any data is loaded, and turns the failure
into the one line that resolves it.

The specific failure seen on this project's machine: a system cuDNN in
``/usr/lib/x86_64-linux-gnu`` shadows the newer copy PyTorch ships inside the
virtual environment, so the two disagree about the sublibrary version.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def bundled_cudnn_dir() -> Path | None:
    """Directory of the cuDNN PyTorch ships with, if that package is installed."""
    candidate = (
        Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    )
    candidate = candidate / "site-packages" / "nvidia" / "cudnn" / "lib"
    return candidate if candidate.is_dir() else None


def check_cudnn_rnn(device: torch.device | str = "cuda") -> str | None:
    """Probe a one-step cuDNN LSTM. Returns a fix-it message, or ``None`` if fine.

    Cheap enough to run unconditionally: a 1x2x2 LSTM allocates a few hundred
    bytes and exercises exactly the kernel a real epoch would hit.
    """
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None

    try:
        probe = torch.nn.LSTM(2, 2, batch_first=True).to(device)
        probe(torch.zeros(1, 2, 2, device=device))
    except RuntimeError as error:
        return _explain(error)
    return None


def _explain(error: RuntimeError) -> str:
    text = str(error)
    if "cudnn" not in text.lower() and "cuDNN" not in text:
        return f"CUDA is present but a minimal LSTM failed:\n  {text}"

    lines = [f"cuDNN is unusable for recurrent layers:\n  {text.splitlines()[0]}"]
    directory = bundled_cudnn_dir()
    if directory is not None:
        lines += [
            "",
            "PyTorch ships its own cuDNN; a system copy on LD_LIBRARY_PATH is shadowing it.",
            "Put the bundled one first, in this shell or in your profile:",
            "",
            f'  export LD_LIBRARY_PATH="{directory}:$LD_LIBRARY_PATH"',
            "",
            "Or fall back to the slower non-cuDNN kernels with --no-cudnn.",
        ]
    return "\n".join(lines)


def disable_cudnn() -> None:
    """Run recurrent layers without cuDNN.

    A real fallback, not a silent one: the kernels are markedly slower, so this
    is worth choosing explicitly rather than defaulting to.
    """
    torch.backends.cudnn.enabled = False
    logger.warning("cuDNN disabled: recurrent layers will use the slower native kernels")
