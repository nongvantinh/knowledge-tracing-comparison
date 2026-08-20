"""YAML experiment configuration: load, merge, validate, freeze.

One config file per runnable experiment, layered so a fact is stated once:

``_base.yaml``            defaults shared by every run
``datasets/<name>.yaml``  everything true of a benchmark regardless of model
``<model>_<dataset>.yaml``  the run itself, overriding only what differs

A file declares its parents with ``_base_`` (a path, or a list of paths,
relative to the file's own directory). Parents are merged left to right and the
child wins, so ``dkt_junyi.yaml`` need only state the handful of keys that make
it different from every other DKT run.

Two rules make the layering safe rather than merely convenient:

* **Merging is recursive for mappings and replacing for everything else.** A
  child that sets ``train.early_stopping.patience`` keeps the sibling keys of
  that block; a child that sets a list replaces it whole, because a
  half-overridden list is never what anyone means.
* **Unknown top-level sections are rejected.** A typo like ``trian:`` would
  otherwise be merged in silently and the real ``train`` block would keep its
  defaults -- the kind of error that surfaces only as an unexplained result
  three weeks later.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.utils.paths import CONFIG_DIR

logger = logging.getLogger(__name__)

BASE_KEY = "_base_"
"""Key naming the parent config(s) of a file."""

REQUIRED_SECTIONS = ("experiment", "data", "model", "train", "eval")
KNOWN_SECTIONS = (*REQUIRED_SECTIONS, "logging")


class ConfigError(ValueError):
    """Raised when a configuration is malformed, incomplete or contradictory."""


# ---------------------------------------------------------------------------
# Loading and merging
# ---------------------------------------------------------------------------


def load_config(path: str | Path, *, overrides: dict[str, Any] | None = None) -> Config:
    """Load a YAML config, resolve its ``_base_`` chain and validate the result.

    Args:
        path: Config file. A bare name is looked up in ``experiments/configs/``.
        overrides: Dotted-key values applied last, e.g. ``{"train.epochs": 1}``.
            This is how the CLI injects ``--epochs`` without editing files.

    Returns:
        A validated :class:`Config`.

    Raises:
        ConfigError: If a file is missing, the ``_base_`` chain is cyclic, a
            required section is absent, or a value is out of range.
    """
    resolved = _resolve_path(path)
    merged = _load_with_bases(resolved, seen=[])
    for dotted, value in (overrides or {}).items():
        _set_dotted(merged, dotted, value)
    merged.pop(BASE_KEY, None)
    config = Config(merged, source=resolved)
    config.validate()
    return config


def _resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.suffix:
        candidate = candidate.with_suffix(".yaml")
    for option in (candidate, CONFIG_DIR / candidate):
        if option.is_file():
            return option.resolve()
    raise ConfigError(f"Config not found: {path!r} (looked in '.' and {CONFIG_DIR})")


def _load_with_bases(path: Path, seen: list[Path]) -> dict[str, Any]:
    """Depth-first merge of a file's parents, then the file itself."""
    if path in seen:
        chain = " -> ".join(p.name for p in [*seen, path])
        raise ConfigError(f"Cyclic {BASE_KEY} chain: {chain}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name} must contain a mapping, got {type(raw).__name__}")

    parents = raw.get(BASE_KEY) or []
    if isinstance(parents, str):
        parents = [parents]

    merged: dict[str, Any] = {}
    for parent in parents:
        parent_path = (path.parent / parent).resolve()
        if not parent_path.is_file():
            raise ConfigError(f"{path.name} declares missing {BASE_KEY}: {parent}")
        merged = deep_merge(merged, _load_with_bases(parent_path, [*seen, path]))
    return deep_merge(merged, raw)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` onto ``base`` without mutating either.

    Mappings merge key by key; every other type is replaced wholesale.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        current = result.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            result[key] = deep_merge(current, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _set_dotted(mapping: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cursor = mapping
    for key in keys[:-1]:
        nxt = cursor.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[key] = nxt
        cursor = nxt
    cursor[keys[-1]] = value


# ---------------------------------------------------------------------------
# The config object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """A validated experiment configuration with dotted-key access.

    Immutable by convention: :meth:`with_overrides` returns a new object rather
    than mutating, so a config written into a result directory always describes
    the run that produced it.
    """

    data: dict[str, Any]
    source: Path | None = None

    # -- access ------------------------------------------------------------

    def get(self, dotted: str, default: Any = None) -> Any:
        """Read a nested value by dotted key, e.g. ``config.get('train.epochs')``."""
        cursor: Any = self.data
        for key in dotted.split("."):
            if not isinstance(cursor, dict) or key not in cursor:
                return default
            cursor = cursor[key]
        return cursor

    def require(self, dotted: str) -> Any:
        """Read a nested value, raising if it is absent."""
        sentinel = object()
        value = self.get(dotted, sentinel)
        if value is sentinel:
            raise ConfigError(f"Missing required config key: {dotted!r}")
        return value

    def section(self, name: str) -> dict[str, Any]:
        """Return one top-level section as a plain dict copy."""
        return copy.deepcopy(self.data.get(name, {}))

    def __getitem__(self, dotted: str) -> Any:
        return self.require(dotted)

    def __contains__(self, dotted: str) -> bool:
        sentinel = object()
        return self.get(dotted, sentinel) is not sentinel

    # -- derived identity --------------------------------------------------

    @property
    def dataset(self) -> str:
        return str(self.require("data.dataset"))

    @property
    def model_name(self) -> str:
        return str(self.require("model.name"))

    @property
    def run_name(self) -> str:
        """Stable identifier used for result and checkpoint directories."""
        configured = self.get("experiment.name")
        return str(configured) if configured else f"{self.model_name}_{self.dataset}"

    # -- transformation ----------------------------------------------------

    def with_overrides(self, overrides: dict[str, Any]) -> Config:
        """Return a new validated config with dotted-key overrides applied."""
        merged = copy.deepcopy(self.data)
        for dotted, value in overrides.items():
            _set_dotted(merged, dotted, value)
        updated = Config(merged, source=self.source)
        updated.validate()
        return updated

    # -- persistence -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)

    def save(self, path: Path) -> Path:
        """Write the fully resolved config next to a run's artefacts.

        The resolved copy, not the source file, is what makes a run
        reproducible: the source may inherit from files that change later.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            path.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")
        else:
            path.write_text(yaml.safe_dump(self.data, sort_keys=True), encoding="utf-8")
        return path

    # -- validation --------------------------------------------------------

    def validate(self) -> Config:
        """Check structure and value ranges, raising :class:`ConfigError`.

        Catching these here rather than at first use matters because the
        alternative is a crash (or worse, a silently wrong run) minutes into
        training on a dataset that takes five minutes just to load.
        """
        unknown = set(self.data) - set(KNOWN_SECTIONS)
        if unknown:
            raise ConfigError(
                f"Unknown top-level section(s): {sorted(unknown)}. "
                f"Known sections: {list(KNOWN_SECTIONS)}"
            )
        missing = [name for name in REQUIRED_SECTIONS if name not in self.data]
        if missing:
            raise ConfigError(f"Missing required section(s): {missing}")

        for key in ("data.dataset", "model.name", "train.batch_size", "train.epochs"):
            self.require(key)

        self._check_positive("train.batch_size", "train.epochs", "data.max_seq_len")
        self._check_positive("train.learning_rate", allow_float=True)

        splits = self.get("data.split.strategy", "by_learner")
        if splits != "by_learner":
            raise ConfigError(
                f"data.split.strategy must be 'by_learner', got {splits!r}. "
                "Splitting by interaction leaks a learner across train and test "
                "and inflates AUC (docs/PLAN.md, task 1.3.3)."
            )

        monitor = self.get("train.early_stopping.monitor", "valid_auc")
        mode = self.get("train.early_stopping.mode", "max")
        if mode not in ("max", "min"):
            raise ConfigError(f"train.early_stopping.mode must be 'max' or 'min', got {mode!r}")
        if monitor.endswith("auc") and mode != "max":
            raise ConfigError(f"Monitoring {monitor!r} with mode={mode!r} would keep the worst run")
        return self

    def _check_positive(self, *keys: str, allow_float: bool = False) -> None:
        for key in keys:
            if key not in self:
                continue
            value = self.get(key)
            valid = isinstance(value, int | float) and not isinstance(value, bool) and value > 0
            if not valid:
                kind = "a positive number" if allow_float else "a positive integer"
                raise ConfigError(f"{key} must be {kind}, got {value!r}")
