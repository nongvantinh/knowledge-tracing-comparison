"""Run the Phase 3 experiment matrix, one training run per subprocess.

The matrix is declared here rather than in a shell loop for three reasons that
all cost real time when they go wrong:

* **It resumes.** A run whose ``metrics.json`` already exists is skipped, so an
  interrupted sweep continues where it stopped instead of repeating a day of
  GPU. That is what makes a multi-day matrix survivable on one laptop.
* **One failure does not end the sweep.** Each run is a subprocess, so an
  out-of-memory error in a GKT run neither kills the queue nor leaks its
  allocator state into the next run. Failures are recorded and the queue
  continues; only a run of consecutive failures aborts, since that means the
  environment broke rather than one configuration.
* **The plan is inspectable before it is expensive.** ``--dry-run`` prints every
  run with a time estimate taken from runs already finished, so a decision to
  cut scope is made from measurements rather than from optimism.

The matrix itself is not symmetric, and the asymmetries must reach the report.
The scope below is the one the project owner approved after the Week-6
measurements came in; it is smaller than the ideal matrix, and the reason is
hardware rather than a judgement about what would be interesting:

* **DKT and AKT** run the full three seeds x five folds on all four datasets.
  They are cheap -- 0.2 to 23 min per run -- so there is no reason to be less
  certain about the main comparison than the data allows.
* **GKT runs one seed and three folds everywhere**, not only on Junyi. One GKT
  fold measures 22 min on statics2011 and 91 min on assist2009; the full
  3 x 5 grid across four datasets is on the order of 200 GPU-hours, against
  roughly 30 for the reduced one. GKT on Junyi additionally runs narrower
  (``hidden_size: 32``, ``batch_size: 8``) because 64 does not fit in 4 GB.
* **GKT does not run on Junyi at all.** One fold is ~15.6 h even at the
  narrowed width, so the main-matrix and RQ2 cells together are ~78 h against
  ~36 h for all of the rest of Phase 3. Both cells are switched off at
  ``RUN_GKT_JUNYI``, which carries the full reasoning. RQ2's quantitative
  conclusion therefore rests on the ``dense``/``transition`` contrast at
  assist2009 and statics2011.

Every cell that runs short of 3 x 5 is marked ``*`` in the generated tables.
That marking is not maintained by hand: ``src/analysis/results.py`` reads the
run count off disk and marks any cell with ``n < 15``, so a reduced cell cannot
silently be printed as a full one. Chapter 4 states the scope and Chapter 5
lists it under Limitations.

Examples:
    uv run python scripts/run_experiment_matrix.py --dry-run
    uv run python scripts/run_experiment_matrix.py --filter model=dkt,akt
    uv run python scripts/run_experiment_matrix.py --max-hours 8
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from src.utils.paths import CONFIG_DIR, PROJECT_ROOT, RESULTS_DIR
from src.utils.torch_env import bundled_cudnn_dir

SEEDS = (42, 1337, 2024)
FOLDS = (0, 1, 2, 3, 4)

#: Datasets in the order Phase 3 works through them: cheapest and most
#: informative first, so a sweep cut short still covers the main comparison.
DATASET_ORDER = ("assist2009", "statics2011", "assist2017", "junyi")

#: Models grouped into two passes. Everything cheap runs across all four
#: datasets first, then GKT. GKT is one to two orders of magnitude slower than
#: the other two, so interleaving it by dataset would bury the complete DKT/AKT
#: picture behind roughly a day of GKT on assist2009 alone.
MODEL_PASSES = (("dkt", "akt"), ("gkt",))

#: Seeds and folds for a GKT cell of the main matrix, on every dataset. Reduced
#: from the full grid on the measured cost of a single fold (91 min on
#: assist2009, 22 on statics2011, and Junyi slower still): the full grid does
#: not fit the project's remaining GPU budget, and a reduced GKT cell that
#: exists is worth more to the comparison than a full one that does not.
GKT_MAIN_REPLICATION = (SEEDS[:1], FOLDS[:3])

#: Whether GKT runs on Junyi at all. **Decided off on 2026-08-21.**
#:
#: This is the one cell the project gives up, and it is a measurement rather
#: than a guess: at the already-narrowed hidden 32 / batch 8 the dataset runs
#: 27.5 min/epoch and GKT early-stops around epoch 34, so one fold is ~15.6 h.
#: The three main-matrix folds plus RQ2's two expert-graph folds are ~78 hours
#: of uninterrupted GPU on a laptop -- more than the entire rest of Phase 3
#: (~36 h) put together, for a cell that could carry no standard deviation and
#: no like-for-like capacity comparison even if it finished.
#:
#: Consequence, which Chapter 4 and Chapter 5 both state: the GKT row on Junyi
#: is **absent**, not small. An absent row with a measured reason beside it is
#: an honest result; a 78-hour sweep abandoned at hour 60 is neither a result
#: nor a saving.
#:
#: Flip to True to re-enable both cells -- worth doing on a GPU of 12 GB or
#: more, where the width penalty disappears along with most of the cost.
RUN_GKT_JUNYI = False

MATRIX_LOG = RESULTS_DIR / "matrix_log.jsonl"


@dataclass(frozen=True)
class Run:
    """One training run: a config, a seed and a fold."""

    model: str
    dataset: str
    seed: int
    fold: int
    overrides: tuple[tuple[str, str], ...] = field(default=())
    tag: str = ""
    """Suffix distinguishing a variant run (RQ sweeps) from the main matrix."""

    @property
    def config(self) -> Path:
        return CONFIG_DIR / f"{self.model}_{self.dataset}.yaml"

    @property
    def name(self) -> str:
        base = f"{self.model}_{self.dataset}"
        suffix = f"_{self.tag}" if self.tag else ""
        return f"{base}{suffix}_seed{self.seed}_fold{self.fold}"

    @property
    def result_dir(self) -> Path:
        return RESULTS_DIR / self.name

    @property
    def done(self) -> bool:
        return (self.result_dir / "metrics.json").exists()

    def command(self) -> list[str]:
        argv = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "train.py"),
            "--config",
            str(self.config),
            "--seed",
            str(self.seed),
            "--fold",
            str(self.fold),
        ]
        for key, value in self.overrides:
            argv += [f"--{key}", value]
        if self.tag:
            argv += ["--output-dir", str(self.result_dir)]
        return argv


def main_matrix() -> list[Run]:
    """The Phase 3 main matrix, in the order it should run.

    Every GKT cell is deliberately smaller than the DKT and AKT cells beside
    it; see this module's docstring for the measurements behind that.
    """
    runs: list[Run] = []
    for models in MODEL_PASSES:
        for dataset in DATASET_ORDER:
            for model in models:
                seeds: Sequence[int]
                folds: Sequence[int]
                if model == "gkt":
                    if dataset == "junyi" and not RUN_GKT_JUNYI:
                        continue
                    seeds, folds = GKT_MAIN_REPLICATION
                else:
                    seeds, folds = SEEDS, FOLDS
                for seed in seeds:
                    for fold in folds:
                        runs.append(Run(model=model, dataset=dataset, seed=seed, fold=fold))
    return runs


# ---------------------------------------------------------------------------
# RQ variants
# ---------------------------------------------------------------------------
#
# Replication here is lower than in the main matrix, and deliberately so. A
# variant answers "does this component matter", which a consistent sign across
# folds already supports; the main matrix answers "which model is better", which
# needs the tighter interval. Where a variant is cheap it still gets the full
# three seeds, because there is no reason to be less certain for free.

#: Seeds and folds for a variant whose model is cheap (AKT, DKT).
CHEAP_REPLICATION = (SEEDS, FOLDS)
#: Seeds and folds for a GKT variant. One GKT fold costs 22 minutes on
#: statics2011 and about 15 hours on Junyi, so the full grid is not affordable.
GKT_REPLICATION = (SEEDS[:1], FOLDS[:3])
#: Seeds and folds for a GKT variant on Junyi: a single fold. This is the
#: harshest cut in the study and the one Chapter 5 must be most explicit about.
#: The two expert graphs are the reason Junyi is in the study at all, so running
#: them at one fold is preferred to not running them; but one fold carries no
#: standard deviation, so RQ2's Junyi rows are read as a direction and as an
#: `isolated_nodes` count, never as a significant difference.
GKT_JUNYI_REPLICATION = (SEEDS[:1], FOLDS[:1])


def rq2_variants() -> list[Run]:
    """RQ2: does the concept graph matter, and which graph?

    ``transition`` is the main matrix run, so only the contrasts appear here.
    Every resulting table must print ``isolated_nodes`` beside the AUC: a
    concept with no outgoing edge makes GKT degenerate into per-concept DKT, and
    on Junyi's expert graphs that is a third to a half of all concepts.

    Replication is uneven here: the assist2009 and statics2011 ``dense``
    contrasts run three folds, the two Junyi expert graphs run one. See
    ``GKT_JUNYI_REPLICATION``.
    """
    contrasts = {
        "assist2009": ["dense"],
        "statics2011": ["dense"],
        # The two expert graphs are the reason Junyi is in the study at all, and
        # dropping them is the study's largest single concession. See
        # RUN_GKT_JUNYI for the measurement that forced it.
        **({"junyi": ["prerequisite", "prerequisite_annotated"]} if RUN_GKT_JUNYI else {}),
    }
    return [
        Run(
            model="gkt",
            dataset=dataset,
            seed=seed,
            fold=fold,
            tag=graph,
            overrides=(("set", f"model.graph.type={graph}"),),
        )
        for dataset, graphs in contrasts.items()
        for graph in graphs
        for seed in (GKT_JUNYI_REPLICATION if dataset == "junyi" else GKT_REPLICATION)[0]
        for fold in (GKT_JUNYI_REPLICATION if dataset == "junyi" else GKT_REPLICATION)[1]
    ]


def rq3_variants() -> list[Run]:
    """RQ3: which of AKT's two ideas earns its keep, on which benchmark?

    Three ablations rather than two. Turning off ``distance_decay`` keeps the
    exponential forgetting but measures distance as the raw positional gap,
    which separates "does forgetting help" from "does context-aware forgetting
    beat positional forgetting" -- a question the original paper does not
    report.
    """
    ablations = {
        "no_rasch": "model.use_rasch=false",
        "plain_attention": "model.monotonic_attention=false",
        "positional_decay": "model.distance_decay=false",
    }
    seeds, folds = CHEAP_REPLICATION
    return [
        Run(
            model="akt",
            dataset=dataset,
            seed=seed,
            fold=fold,
            tag=tag,
            overrides=(("set", override),),
        )
        for dataset in ("assist2009", "statics2011", "assist2017")
        for tag, override in ablations.items()
        for seed in seeds
        for fold in folds
    ]


def rq1_variants() -> list[Run]:
    """RQ1: how much of each model's quality depends on how long the history is.

    The window sweep is only half of RQ1 and the expensive half. The other half
    -- accuracy as a function of position within the sequence -- needs no new
    training at all, because it is recomputed from the saved checkpoints by
    ``scripts/analyse_rq1.py``.

    GKT is excluded: three window sizes times its cost would dominate the entire
    Phase 3 budget, and the question is about sequence length rather than about
    graphs.
    """
    seeds, folds = SEEDS[:1], FOLDS[:3]
    return [
        Run(
            model=model,
            dataset=dataset,
            seed=seed,
            fold=fold,
            tag=f"len{length}",
            overrides=(("max-seq-len", str(length)),),
        )
        for dataset in ("assist2009", "statics2011", "junyi")
        for model in ("dkt", "akt")
        for length in (50, 100)  # 200 is the main matrix
        for seed in seeds
        for fold in folds
    ]


VARIANT_SETS = {"rq1": rq1_variants, "rq2": rq2_variants, "rq3": rq3_variants}


# -- time estimates -----------------------------------------------------------


def measured_seconds() -> dict[tuple[str, str], float]:
    """Mean wall-clock seconds per finished run, keyed by (model, dataset).

    Read from the runs already on disk rather than hard-coded, so an estimate
    printed today reflects this machine rather than the one the numbers in
    docs/PLAN.md were taken on.
    """
    totals: dict[tuple[str, str], list[float]] = {}
    for directory in RESULTS_DIR.glob("*_seed*_fold*"):
        metrics = directory / "metrics.json"
        if directory.name.endswith("_smoke") or not metrics.exists():
            continue
        try:
            profile = json.loads(metrics.read_text())["profile"]
        except (json.JSONDecodeError, KeyError):
            continue
        model, dataset = directory.name.split("_")[:2]
        totals.setdefault((model, dataset), []).append(float(profile["total_seconds"]))
    return {key: sum(values) / len(values) for key, values in totals.items()}


def estimate(runs: Iterable[Run], seconds: dict[tuple[str, str], float]) -> tuple[float, int]:
    """Total estimated seconds, and how many runs had no measurement to go on."""
    total, unknown = 0.0, 0
    for run in runs:
        measured = seconds.get((run.model, run.dataset))
        if measured is None:
            unknown += 1
        else:
            total += measured
    return total, unknown


def human(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.1f}min"
    return f"{seconds / 3600:.1f}h"


# -- execution ----------------------------------------------------------------


def child_environment() -> dict[str, str]:
    """Environment for train.py, with the bundled cuDNN put ahead of the system one.

    Without this every run on this machine fails the cuDNN preflight probe. It
    belongs here rather than in a shell wrapper: a sweep that dies eight hours
    in on an environment variable is the failure this whole script exists to
    avoid.
    """
    environment = dict(os.environ)
    directory = bundled_cudnn_dir()
    if directory is not None:
        existing = environment.get("LD_LIBRARY_PATH", "")
        environment["LD_LIBRARY_PATH"] = f"{directory}{os.pathsep}{existing}".rstrip(os.pathsep)
    return environment


def record(run: Run, status: str, seconds: float, returncode: int) -> None:
    MATRIX_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": status,
        "seconds": round(seconds, 1),
        "returncode": returncode,
        **asdict(run),
    }
    with MATRIX_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def execute(run: Run, environment: dict[str, str]) -> tuple[str, float, int]:
    start = time.perf_counter()
    completed = subprocess.run(
        run.command(), env=environment, cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    elapsed = time.perf_counter() - start
    if completed.returncode == 0:
        return "ok", elapsed, 0
    tail = (completed.stdout + completed.stderr).strip().splitlines()
    for line in tail[-4:]:
        print(f"        | {line}")
    return "failed", elapsed, completed.returncode


# -- CLI ----------------------------------------------------------------------


def parse_filter(text: str | None) -> dict[str, set[str]]:
    """``model=dkt,akt dataset=junyi`` -> ``{"model": {"dkt", "akt"}, ...}``."""
    selected: dict[str, set[str]] = {}
    for clause in (text or "").split():
        if not clause:
            continue
        key, _, values = clause.partition("=")
        if not values:
            raise SystemExit(f"--filter expects key=value, got {clause!r}")
        selected[key.strip()] = {value.strip() for value in values.split(",")}
    return selected


def matches(run: Run, selected: dict[str, set[str]]) -> bool:
    return all(str(getattr(run, key, None)) in values for key, values in selected.items())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the plan with time estimates, run nothing."
    )
    parser.add_argument(
        "--variants",
        help=(
            "Run RQ variants instead of the main matrix: 'rq1', 'rq2', 'rq3', "
            "comma-separated, or 'all'. The main matrix comes first by default "
            "because a variant without a baseline to compare against says nothing."
        ),
    )
    parser.add_argument(
        "--filter",
        help="Restrict the matrix, e.g. 'model=dkt,akt dataset=assist2009'.",
    )
    parser.add_argument("--max-runs", type=int, help="Stop after this many runs in this session.")
    parser.add_argument(
        "--max-hours",
        type=float,
        help="Stop before starting a run once this many hours have elapsed.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-run configurations that already have metrics.json."
    )
    parser.add_argument(
        "--abort-after",
        type=int,
        default=3,
        help="Give up after this many consecutive failures (default 3).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    selected = parse_filter(args.filter)

    if args.variants:
        names = list(VARIANT_SETS) if args.variants == "all" else args.variants.split(",")
        unrecognised = [name for name in names if name not in VARIANT_SETS]
        if unrecognised:
            print(f"[fail] unknown variant set {unrecognised}; known: {sorted(VARIANT_SETS)}")
            return 2
        candidates = [run for name in names for run in VARIANT_SETS[name]()]
    else:
        candidates = main_matrix()
    planned = [run for run in candidates if matches(run, selected)]
    pending = planned if args.force else [run for run in planned if not run.done]
    seconds = measured_seconds()

    total, unknown = estimate(pending, seconds)
    print(
        f"matrix: {len(planned)} run(s) selected, {len(planned) - len(pending)} already done, "
        f"{len(pending)} to run"
    )
    if pending:
        print(
            f"estimate: {human(total)} for the {len(pending) - unknown} run(s) with a "
            f"measurement; {unknown} run(s) have none yet and are not counted"
        )
    if args.dry_run:
        for run in pending:
            known = seconds.get((run.model, run.dataset))
            print(f"  {run.name:<44} {human(known) if known else '?':>8}")
        return 0
    if not pending:
        print("[ok]   nothing to do")
        return 0

    environment = child_environment()
    started = time.perf_counter()
    failures = 0
    counts = {"ok": 0, "failed": 0}

    for index, run in enumerate(pending, start=1):
        if args.max_runs and counts["ok"] + counts["failed"] >= args.max_runs:
            print(f"[stop] --max-runs {args.max_runs} reached")
            break
        if args.max_hours and (time.perf_counter() - started) / 3600 >= args.max_hours:
            print(f"[stop] --max-hours {args.max_hours} reached")
            break

        print(f"[{index}/{len(pending)}] {run.name} ...", flush=True)
        status, elapsed, returncode = execute(run, environment)
        record(run, status, elapsed, returncode)
        counts[status] += 1
        failures = 0 if status == "ok" else failures + 1
        print(f"        {status} in {human(elapsed)}", flush=True)

        if failures >= args.abort_after:
            print(
                f"[fail] {failures} consecutive failures; the environment is likely broken "
                "rather than one configuration. Fix it and re-run -- finished runs are skipped."
            )
            return 1

    elapsed = time.perf_counter() - started
    print(f"[ok]   {counts['ok']} ok, {counts['failed']} failed, {human(elapsed)} elapsed")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
