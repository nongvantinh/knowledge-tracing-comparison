"""Evaluation of predictive quality and computational cost.

Modules
-------
metrics.py      AUC, ACC, RMSE and the majority-class baseline, all computed
                over valid (unpadded) timesteps only.                   [done]
profiler.py     Seconds per epoch, peak GPU memory, parameter count.    [done]
analysis.py     Sequence-length / graph-density / attention ablations.
                                                                     [planned]
report.py       Aggregate runs into LaTeX tables under
                ``reports/latex/tables``.                            [planned]
"""

__all__: list[str] = []
