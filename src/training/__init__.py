"""Training utilities shared by all three models.

One loop trains DKT, GKT and AKT, which is what makes Chapter 4's comparison a
comparison of models rather than of training setups.

Modules
-------
trainer.py       Epoch loop, validation, early stopping on AUC, checkpointing
                 and exact resume.                                      [done]
loss.py          Masked binary cross-entropy plus the next-step alignment
                 helper; model-specific penalties arrive via
                 ``BaseKTModel.regularisation()``.                      [done]
scheduler.py     Learning-rate schedules.                            [planned]
hpo.py           Hyper-parameter search driven by ``experiments/configs``.
                                                                     [planned]
"""

__all__: list[str] = []
