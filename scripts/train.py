"""Train one model on one dataset fold from a YAML config.

The config is the record of the run: whatever the CLI overrides, the fully
resolved config is written next to the results, so a directory in
``experiments/results/`` always says exactly what produced it.

Examples:
    uv run python scripts/train.py --model dkt --dataset assist2009 --fold 0
    uv run python scripts/train.py --config experiments/configs/dkt_junyi.yaml
    uv run python scripts/train.py --model dkt --dataset assist2009 --smoke
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from src.data.dataset import build_bundle, build_loader
from src.data.graph_builder import graph_for_config
from src.data.loader import DATASETS
from src.models.registry import available, build_from_config, get_model_class
from src.training.trainer import Trainer, TrainerConfig
from src.utils.config import Config, ConfigError, load_config
from src.utils.logging import setup_logging
from src.utils.paths import PROCESSED_DIR, RESULTS_DIR
from src.utils.seed import seed_everything
from src.utils.torch_env import check_cudnn_rnn, disable_cudnn

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        help="Config file. Defaults to experiments/configs/<model>_<dataset>.yaml.",
    )
    parser.add_argument("--model", choices=[*available(), "dkt", "gkt", "akt"], help="Model name.")
    parser.add_argument("--dataset", choices=sorted(DATASETS), help="Dataset key.")
    parser.add_argument("--fold", type=int, default=0, help="Cross-validation fold (default 0).")
    parser.add_argument("--seed", type=int, help="Override experiment.seed.")
    parser.add_argument("--epochs", type=int, help="Override train.epochs.")
    parser.add_argument("--batch-size", type=int, help="Override train.batch_size.")
    parser.add_argument("--learning-rate", type=float, help="Override train.learning_rate.")
    parser.add_argument("--max-seq-len", type=int, help="Override data.max_seq_len (RQ1 sweep).")
    parser.add_argument("--device", help="Override train.device (cuda | cpu).")
    parser.add_argument("--output-dir", help="Override the result directory.")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Force deterministic kernels. Slower; use for runs that feed the report.",
    )
    parser.add_argument(
        "--no-test",
        action="store_true",
        help="Skip the final test-split evaluation (keeps the split untouched).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One epoch, tiny batches, no progress bar. Wiring check, not a result.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve config and data, print the plan, then exit without training.",
    )
    parser.add_argument(
        "--no-cudnn",
        action="store_true",
        help="Run recurrent layers without cuDNN. Slower; use when cuDNN is misconfigured.",
    )
    parser.add_argument("--resume", help="Checkpoint to resume from (usually last.pt).")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        metavar="KEY=VALUE",
        help=(
            "Override any config key, e.g. --set model.graph.type=dense. Repeatable. "
            "This is how RQ2's graph variants and RQ3's ablations run without a "
            "config file per combination, which would be 20-odd near-identical files."
        ),
    )
    return parser


def parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    """Parse ``--set key=value`` into config overrides, typed by YAML rules.

    Values go through the YAML scalar parser, so ``false`` is a boolean and
    ``0.5`` is a float. Passing them as strings instead would silently turn
    ``--set model.use_rasch=false`` into a truthy string and run the opposite
    of the requested ablation.
    """
    overrides: dict[str, Any] = {}
    for pair in pairs or []:
        key, separator, value = pair.partition("=")
        if not separator:
            raise ConfigError(f"--set expects KEY=VALUE, got {pair!r}")
        overrides[key.strip()] = yaml.safe_load(value)
    return overrides


def resolve_config(args: argparse.Namespace) -> Config:
    """Pick the config file and apply CLI overrides.

    Raises:
        ConfigError: If neither --config nor both of --model/--dataset are given.
    """
    if args.config:
        path = args.config
    elif args.model and args.dataset:
        path = f"{args.model}_{args.dataset}.yaml"
    else:
        raise ConfigError("Pass --config, or both --model and --dataset.")

    overrides: dict[str, Any] = {}
    for value, key in (
        (args.seed, "experiment.seed"),
        (args.epochs, "train.epochs"),
        (args.batch_size, "train.batch_size"),
        (args.learning_rate, "train.learning_rate"),
        (args.max_seq_len, "data.max_seq_len"),
        (args.device, "train.device"),
    ):
        if value is not None:
            overrides[key] = value
    # Explicit --set wins over the flag shorthands above, and is applied before
    # --smoke so a smoke run stays a smoke run.
    overrides.update(parse_overrides(args.overrides))
    if args.smoke:
        overrides.update({"train.epochs": 1, "train.batch_size": 8, "logging.tensorboard": False})

    config = load_config(path, overrides=overrides)
    if args.model and config.model_name != args.model:
        raise ConfigError(
            f"--model {args.model!r} contradicts {path}: model.name={config.model_name!r}"
        )
    if args.dataset and config.dataset != args.dataset:
        raise ConfigError(
            f"--dataset {args.dataset!r} contradicts {path}: data.dataset={config.dataset!r}"
        )
    return config


def check_subsample(config: Config, meta: dict) -> None:
    """Fail if the processed data was not built with the sampling the config claims.

    Junyi's config declares ``data.subsample_learners: 20000``; training against
    the full 191,874-learner build instead would silently produce a result the
    report describes wrongly. The check is cheap and the failure mode is not.
    """
    declared = config.get("data.subsample_learners")
    actual = meta.get("config", {}).get("subsample_learners")
    if declared == actual:
        return
    raise ConfigError(
        f"{config.dataset}: config declares data.subsample_learners={declared!r} but "
        f"{config.get('data.processed_name', config.dataset)}/meta.json was built with "
        f"{actual!r}. Rebuild:\n"
        f"  uv run python scripts/preprocess.py --dataset {config.dataset}"
        + (f" --max-learners {declared}" if declared else "")
        + f"\n  uv run python scripts/build_graph.py --dataset {config.dataset}"
    )


def main() -> int:
    args = build_parser().parse_args()

    try:
        config = resolve_config(args)
    except ConfigError as error:
        print(f"[fail] {error}")
        return 2

    # A config-level check, so it runs before any environment probing or data
    # loading: those take minutes on Junyi and this takes microseconds.
    try:
        needs_graph = get_model_class(config.model_name).needs_graph
    except KeyError:
        needs_graph = False
    if needs_graph and not config.get("model.graph"):
        print(
            f"[fail] {config.model_name} needs a concept graph but the config has no "
            "model.graph block. Without one it would silently train on an edgeless "
            "graph, which is per-concept DKT reported under a GKT heading."
        )
        return 2

    seed = int(config.get("experiment.seed", 42))
    # The seed belongs in the directory name. Phase 3 runs three seeds per
    # configuration, and without it the second seed would overwrite the first --
    # silently, leaving a mean-and-standard-deviation table computed from one
    # number repeated three times.
    run_name = f"{config.run_name}_seed{seed}_fold{args.fold}"
    # A smoke run is a wiring check, not a result. Writing it beside real runs
    # would silently overwrite one epoch's numbers over a converged run's.
    result_name = f"{run_name}_smoke" if args.smoke else run_name
    output_dir = Path(args.output_dir) if args.output_dir else RESULTS_DIR / result_name
    setup_logging(config.get("logging.level", "INFO"), run_name=result_name)

    seed_everything(seed, deterministic=args.deterministic)

    # Probe cuDNN before loading data: on Junyi that load takes minutes, and a
    # runtime mismatch would otherwise surface as a stack trace after the wait.
    # A dry run never reaches a kernel, so it must not require a working one.
    if args.no_cudnn:
        disable_cudnn()
    elif not args.dry_run:
        problem = check_cudnn_rnn(config.get("train.device", "cuda"))
        if problem is not None:
            print(f"[fail] {problem}")
            return 4

    processed_name = str(config.get("data.processed_name", config.dataset))
    processed = PROCESSED_DIR / processed_name
    if not (processed / "meta.json").exists():
        print(
            f"[fail] {processed} does not exist. Run:\n"
            f"  uv run python scripts/preprocess.py --dataset {config.dataset}"
            + (
                f" --max-learners {config.get('data.subsample_learners')}"
                if config.get("data.subsample_learners")
                else ""
            )
        )
        return 1

    bundle = build_bundle(
        config.dataset,
        fold=args.fold,
        processed_dir=processed,
        max_seq_len=int(config.get("data.max_seq_len", 200)),
    )
    try:
        check_subsample(config, bundle.meta)
    except ConfigError as error:
        print(f"[fail] {error}")
        return 2

    overlap = bundle.learner_overlap
    if any(overlap.values()):
        print(f"[fail] learner leakage between splits: {overlap}")
        return 1

    if args.smoke:
        config = config.with_overrides({"train.num_workers": 0})

    workers = int(config.get("train.num_workers", 0))
    loaders = {
        "train": build_loader(
            bundle.train,
            batch_size=int(config["train.batch_size"]),
            shuffle=True,
            num_workers=workers,
            seed=seed,
        ),
        "valid": build_loader(
            bundle.valid, batch_size=int(config["train.batch_size"]), num_workers=workers, seed=seed
        ),
        "test": build_loader(
            bundle.test, batch_size=int(config["train.batch_size"]), num_workers=workers, seed=seed
        ),
    }

    trainer_config = TrainerConfig.from_config(config)
    trainer_config.progress = not args.smoke

    if args.dry_run:
        print(
            json.dumps(
                {"run": run_name, "output_dir": str(output_dir), **bundle.describe()}, indent=2
            )
        )
        print(
            f"[ok]   dry run: config and data resolve cleanly; "
            f"model {config.model_name!r} not built"
        )
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)

    # A model whose config declares a graph gets it resolved here: building one
    # needs the processed directory, which the registry deliberately knows
    # nothing about.
    extras: dict[str, Any] = {}
    if config.get("model.graph"):
        try:
            extras["adjacency"] = graph_for_config(config, processed)
        except (FileNotFoundError, ValueError) as error:
            print(f"[fail] {error}")
            return 1

    try:
        model = build_from_config(
            config,
            n_concepts=bundle.n_concepts,
            n_questions=bundle.n_questions,
            extras=extras,
        )
    except KeyError as error:
        print(
            f"[fail] {error}\n"
            "       Check model.name in the config against the registered names "
            "above; --dry-run verifies the rest of the pipeline without one."
        )
        return 3

    writer = None
    if config.get("logging.tensorboard", False):
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))

    trainer = Trainer(
        model, trainer_config, output_dir=output_dir, run_name=run_name, writer=writer
    )
    if args.resume:
        trainer.load_checkpoint(Path(args.resume))

    config.save(output_dir / "config.yaml")
    result = trainer.fit(
        loaders["train"], loaders["valid"], test_loader=None if args.no_test else loaders["test"]
    )
    if writer is not None:
        writer.close()

    print(
        f"[ok]   {run_name}: best {trainer_config.monitor}={result.best_score:.4f} "
        f"@ epoch {result.best_epoch} -> {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
