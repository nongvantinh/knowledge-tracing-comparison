"""Dataset acquisition and preprocessing for Knowledge Tracing benchmarks.

Modules
-------
loader.py         Dataset registry, download, raw -> canonical DataFrame.
preprocessor.py   Cleaning, padded sequence building, leakage-free splitting.
graph_builder.py  Knowledge-concept graphs for GKT (dense/transition/prerequisite).
dataset.py        ``torch.utils.data.Dataset`` wrapper (Phase 2).

Benchmarks: ASSISTments2009, ASSISTments2017, Statics2011, Junyi Academy.
Only ASSISTments2009 downloads without credentials; see ``data/raw/README.md``.
"""

from src.data.loader import (
    DATASETS,
    DatasetNotDownloaded,
    DatasetSpec,
    ManualDownloadRequired,
    availability,
    download,
    get_spec,
    load_raw,
)
from src.data.preprocessor import PreprocessConfig, SequenceBundle

__all__ = [
    "DATASETS",
    "DatasetNotDownloaded",
    "DatasetSpec",
    "ManualDownloadRequired",
    "PreprocessConfig",
    "SequenceBundle",
    "availability",
    "download",
    "get_spec",
    "load_raw",
]
