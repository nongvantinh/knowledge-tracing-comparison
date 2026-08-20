"""Model wrappers for the three Knowledge Tracing generations under study.

Every wrapper implements the same contract so that training and evaluation stay
model agnostic:

    forward(concepts, responses, questions=None, mask=None) -> predictions

Modules
-------
base.py     Abstract ``BaseKTModel``: the contract above, plus the shared
            causality check every model must pass.                      [done]
registry.py Name -> class lookup driven by the experiment YAML configs.  [done]
dkt.py      Deep Knowledge Tracing (Piech et al., 2015) - LSTM/RNN.     [done]
gkt.py      Graph Knowledge Tracing (Nakagawa et al., 2019) - GNN.      [done]
akt.py      Attentive Knowledge Tracing (Ghosh et al., 2020) - monotonic
            attention + Rasch embeddings.                               [done]
"""

# Importing the concrete models here is what puts them in the registry, so that
# `model.name: dkt` in a YAML file is enough to construct one.
from src.models import akt as _akt  # noqa: E402,F401
from src.models import dkt as _dkt  # noqa: E402,F401
from src.models import gkt as _gkt  # noqa: E402,F401

__all__: list[str] = []
