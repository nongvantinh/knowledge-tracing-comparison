"""Knowledge Tracing comparison study: DKT (2015), GKT (2019), AKT (2020).

Package layout
--------------
src.data        Dataset download, parsing and sequence preprocessing.
src.models      Thin wrappers exposing DKT / GKT / AKT behind one interface.
src.training    Training loop, optimiser setup, early stopping, checkpointing.
src.evaluation  Metrics (AUC, ACC, RMSE) and cost profiling (time, GPU memory).
src.utils       Configuration loading, logging, seeding, plotting helpers.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
