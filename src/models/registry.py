"""Name -> model-class lookup, so YAML alone decides what gets trained.

``model.name: dkt`` in a config must be enough to construct the model; the
trainer never imports a concrete model (docs/PLAN.md, task 2.1.2). Registration
is by decorator at class definition, so adding a model means adding one file and
importing it here -- never editing a dispatch chain in the trainer.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

from src.models.base import BaseKTModel

logger = logging.getLogger(__name__)

_REGISTRY: dict[str, type[BaseKTModel]] = {}

T = TypeVar("T", bound=BaseKTModel)


def register(name: str) -> Callable[[type[T]], type[T]]:
    """Register a model class under ``name``.

    Raises:
        ValueError: If the name is already taken. Silent replacement would make
            which class ran depend on import order.
    """

    def decorator(cls: type[T]) -> type[T]:
        key = name.lower()
        if key in _REGISTRY and _REGISTRY[key] is not cls:
            raise ValueError(
                f"model name {key!r} is already registered to {_REGISTRY[key].__name__}"
            )
        _REGISTRY[key] = cls
        return cls

    return decorator


def available() -> list[str]:
    """Registered model names, sorted."""
    return sorted(_REGISTRY)


def get_model_class(name: str) -> type[BaseKTModel]:
    """Look up a model class by name.

    Raises:
        KeyError: With the list of known names, so a typo is self-explaining.
    """
    key = name.lower()
    try:
        return _REGISTRY[key]
    except KeyError:
        known = ", ".join(available()) or "none registered yet"
        raise KeyError(f"Unknown model {name!r}. Registered models: {known}") from None


def build_model(
    name: str,
    *,
    n_concepts: int,
    n_questions: int | None = None,
    **hyperparameters: Any,
) -> BaseKTModel:
    """Construct a registered model.

    Vocabulary sizes come from the dataset's ``meta.json`` and are passed
    positionally, so a config can never disagree with the data it trains on.
    Everything else comes from the config's ``model`` section.
    """
    cls = get_model_class(name)
    model = cls(n_concepts=n_concepts, n_questions=n_questions, **hyperparameters)
    logger.info("built %s", model.describe())
    return model


def build_from_config(
    config: Any, *, n_concepts: int, n_questions: int | None = None
) -> BaseKTModel:
    """Construct the model a :class:`~src.utils.config.Config` describes.

    Keys consumed by the trainer rather than the model (``name``, and GKT's
    ``graph`` block, which the trainer resolves into a tensor) are stripped here
    so a model's ``__init__`` only ever sees its own hyper-parameters.
    """
    section = dict(config.section("model"))
    name = section.pop("name")
    section.pop("graph", None)
    return build_model(name, n_concepts=n_concepts, n_questions=n_questions, **section)
