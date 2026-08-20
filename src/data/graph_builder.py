"""Knowledge-concept graph construction for GKT.

GKT propagates messages over a directed graph whose nodes are knowledge
concepts. The original paper (Nakagawa et al., 2019) shows the graph is the
single most consequential design choice, so we build three variants and treat
graph density as an independent variable for RQ2 (see ``docs/PLAN.md``).

Variants
--------
``dense``
    Every concept connected to every other. The no-structure control: it tells
    us how much of GKT's gain comes from message passing per se rather than from
    the particular relations encoded.
``transition``
    Estimated from data as ``P(next = j | current = i)`` over consecutive
    interactions of the same learner. This is what GKT itself proposes when no
    expert graph exists, and it is the only option for ASSISTments and Statics.
``prerequisite``
    The expert-authored knowledge map: Junyi's ``junyi_Exercise_table.csv``
    names, for each exercise, the parent exercise(s) a learner is expected to
    master first. 742 of its 837 exercises carry at least one parent, so this is
    the densest expert signal in the release. Only Junyi Academy ships such a
    file, which is precisely why the proposal includes that benchmark.
``prerequisite_annotated``
    The crowd-annotated alternative: ``relationship_annotation_training.csv``
    scores 1,131 exercise pairs on a 1-9 mean-opinion scale. It covers only 361
    exercises, but its weights are graded rather than binary, which gives RQ2 a
    second, differently-shaped expert graph to sweep against.

All builders return a dense ``float32`` matrix of shape
``(concept_vocab_size, concept_vocab_size)`` including the padding row/column
(index 0, left all-zero) so the matrix can be indexed directly by concept index.
``A[i, k]`` is the weight of the edge *from* ``i`` *to* ``k``: answering concept
``i`` sends a message to ``k``. A concept with an all-zero row therefore sends
nothing, and :class:`src.models.gkt.GKT` degenerates to per-concept DKT there --
which is why :func:`describe` reports ``isolated_nodes`` and every RQ2 table has
to print it.

:func:`graph_for_config` is the single place a config's ``model.graph`` block
becomes a matrix, so training, evaluation and the RQ2 sweep cannot disagree
about which graph a run used.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GRAPH_TYPES = ("dense", "transition", "prerequisite", "prerequisite_annotated")

JUNYI_SCORE_SCALE = 9.0
"""Ceiling of Junyi's mean-opinion annotation scale, used to rescale to [0, 1]."""


def build_dense(n_concepts_with_pad: int) -> np.ndarray:
    """Fully connected graph with no self-loops, row-normalised."""
    matrix = np.ones((n_concepts_with_pad, n_concepts_with_pad), dtype=np.float32)
    matrix[0, :] = 0.0
    matrix[:, 0] = 0.0
    np.fill_diagonal(matrix, 0.0)
    return row_normalise(matrix)


def build_transition(
    concepts: np.ndarray,
    mask: np.ndarray,
    n_concepts_with_pad: int,
    *,
    self_loops: bool = False,
) -> np.ndarray:
    """Estimate ``P(next concept = j | current concept = i)`` from sequences.

    Args:
        concepts: ``(n_sequences, max_seq_len)`` concept indices, 0 = padding.
        mask: ``(n_sequences, max_seq_len)`` bool, True where the step is real.
        n_concepts_with_pad: Concept vocabulary size including the padding slot.
        self_loops: Keep ``i -> i`` transitions. Off by default: a learner
            repeating the same concept says nothing about *between*-concept
            structure, and leaving them in dominates the row mass.

    Returns:
        Row-normalised transition matrix.
    """
    counts = np.zeros((n_concepts_with_pad, n_concepts_with_pad), dtype=np.float64)

    current = concepts[:, :-1]
    following = concepts[:, 1:]
    valid = mask[:, :-1] & mask[:, 1:]

    sources = current[valid].astype(np.int64)
    targets = following[valid].astype(np.int64)
    if not self_loops:
        keep = sources != targets
        sources, targets = sources[keep], targets[keep]

    np.add.at(counts, (sources, targets), 1.0)
    counts[0, :] = 0.0
    counts[:, 0] = 0.0

    logger.info(
        "transition graph: %s observed transitions over %s concept pairs",
        int(counts.sum()),
        int((counts > 0).sum()),
    )
    return row_normalise(counts.astype(np.float32))


def build_prerequisite(
    exercise_table_path: Path,
    concept_vocab: dict[str, int],
    n_concepts_with_pad: int,
    *,
    name_column: str = "name",
    prerequisite_column: str = "prerequisites",
    separator: str = ",",
) -> np.ndarray:
    """Build the expert knowledge-map graph from Junyi's exercise table.

    Each row names an exercise and the parent exercise(s) shown above it in
    Junyi's knowledge map. Edges point *from the prerequisite to the dependent*
    exercise, matching GKT's reading of an edge as "mastery here informs
    mastery there". 189 of the 742 annotated exercises list several parents,
    comma separated.

    Args:
        exercise_table_path: ``junyi_Exercise_table.csv``.
        concept_vocab: Mapping from raw concept id to index, from preprocessing.
        n_concepts_with_pad: Concept vocabulary size including padding.
        name_column: Column holding the exercise name.
        prerequisite_column: Column holding its parent exercise(s).
        separator: Character joining several parents in one cell.

    Returns:
        Row-normalised, unweighted directed adjacency matrix.
    """
    frame = _read_annotation(exercise_table_path, (name_column, prerequisite_column))

    matrix = np.zeros((n_concepts_with_pad, n_concepts_with_pad), dtype=np.float32)
    kept = skipped = 0
    for child, parents in zip(
        frame[name_column].astype(str), frame[prerequisite_column], strict=True
    ):
        if pd.isna(parents):
            continue
        target = concept_vocab.get(child)
        for parent in str(parents).split(separator):
            source = concept_vocab.get(parent.strip())
            if source is None or target is None:
                skipped += 1
                continue
            matrix[source, target] = 1.0
            kept += 1

    _log_expert_graph("knowledge map", kept, skipped, exercise_table_path)
    return row_normalise(matrix)


def build_prerequisite_annotated(
    annotation_paths: Path | Sequence[Path],
    concept_vocab: dict[str, int],
    n_concepts_with_pad: int,
    *,
    threshold: float = 0.5,
    source_column: str = "Exercise_A",
    target_column: str = "Exercise_B",
    weight_column: str | None = "Prerequisite_avg",
    score_scale: float = JUNYI_SCORE_SCALE,
) -> np.ndarray:
    """Build a graph from crowd-annotated prerequisite scores (Junyi).

    ``relationship_annotation_{training,testing}.csv`` score each ordered
    exercise pair on similarity, difficulty and prerequisite relations; the last
    is the one that matches GKT's notion of a directed dependency edge. Raw
    scores are mean opinion scores on a 1-9 scale, so they are divided by
    ``score_scale`` before thresholding -- ``threshold`` therefore always means
    the same thing on a [0, 1] scale, whichever expert file it is applied to.

    Both annotation files are read by default. Their train/test split belongs to
    the *original paper's* task of predicting exercise relationships, not to
    ours: here the annotations are input, never a label, so holding half of them
    back would only thin the graph. The two files share a schema and no exercise
    pair appears in both. Anything that later *learns* a graph and scores it
    against these annotations must restore the split.

    Args:
        annotation_paths: One CSV, or several to merge.
        concept_vocab: Mapping from raw concept id to index, from preprocessing.
        n_concepts_with_pad: Concept vocabulary size including padding.
        threshold: Minimum rescaled score for an edge to be kept.
        source_column: Column naming the prerequisite exercise.
        target_column: Column naming the dependent exercise.
        weight_column: Column holding the score, or ``None`` for unweighted.
        score_scale: Value that a maximal annotation score takes.

    Returns:
        Row-normalised directed adjacency matrix.

    Raises:
        ValueError: If no edge survives the threshold and vocabulary matching.
    """
    paths = [annotation_paths] if isinstance(annotation_paths, Path) else list(annotation_paths)
    frame = pd.concat(
        [_read_annotation(path, (source_column, target_column)) for path in paths],
        ignore_index=True,
    )

    matrix = np.zeros((n_concepts_with_pad, n_concepts_with_pad), dtype=np.float32)
    kept = skipped = 0
    weights = (
        frame[weight_column] / score_scale
        if weight_column and weight_column in frame
        else pd.Series(1.0, index=frame.index)
    )

    for source, target, weight in zip(
        frame[source_column].astype(str), frame[target_column].astype(str), weights, strict=True
    ):
        if pd.isna(weight) or float(weight) < threshold:
            continue
        i, j = concept_vocab.get(source), concept_vocab.get(target)
        if i is None or j is None:
            skipped += 1
            continue
        matrix[i, j] = float(weight)
        kept += 1

    _log_expert_graph("annotation", kept, skipped, paths)
    if kept == 0:
        raise ValueError(
            f"No prerequisite edge survived threshold={threshold} and vocabulary matching; "
            "check that concept ids in the annotation file match the interaction log."
        )
    return row_normalise(matrix)


def _read_annotation(path: Path, required: tuple[str, ...]) -> pd.DataFrame:
    """Read an expert file, tolerating the UTF-8 BOM Junyi ships in one of them."""
    frame = pd.read_csv(path, encoding="utf-8-sig")
    for column in required:
        if column not in frame:
            raise KeyError(f"{path.name} has no column {column!r}; found {list(frame.columns)}")
    return frame


def _log_expert_graph(kind: str, kept: int, skipped: int, paths: Path | list[Path]) -> None:
    names = [paths.name] if isinstance(paths, Path) else [path.name for path in paths]
    logger.info(
        "prerequisite graph from %s (%s): kept %s edges, skipped %s pairs whose exercises "
        "are absent from the interaction data",
        " + ".join(names),
        kind,
        kept,
        skipped,
    )


# ---------------------------------------------------------------------------
# Shared operations
# ---------------------------------------------------------------------------


def row_normalise(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to sum to 1, leaving all-zero rows untouched."""
    matrix = matrix.astype(np.float32, copy=True)
    totals = matrix.sum(axis=1, keepdims=True)
    np.divide(matrix, totals, out=matrix, where=totals > 0)
    return matrix


def prune(matrix: np.ndarray, threshold: float) -> np.ndarray:
    """Drop edges below ``threshold`` and renormalise.

    This is the knob RQ2 sweeps: raising the threshold monotonically lowers
    density, letting us plot AUC against density on one axis.
    """
    pruned = np.where(matrix >= threshold, matrix, 0.0).astype(np.float32)
    return row_normalise(pruned)


def density(matrix: np.ndarray) -> float:
    """Edge density ``|E| / |V|^2`` over real concepts, excluding padding."""
    core = matrix[1:, 1:]
    n_nodes = core.shape[0]
    if n_nodes == 0:
        return 0.0
    return float((core > 0).sum() / (n_nodes * n_nodes))


def describe(matrix: np.ndarray) -> dict[str, float]:
    """Summary statistics reported alongside every RQ2 run."""
    core = matrix[1:, 1:]
    out_degree = (core > 0).sum(axis=1)
    return {
        "n_nodes": float(core.shape[0]),
        "n_edges": float((core > 0).sum()),
        "density": density(matrix),
        "out_degree_mean": float(out_degree.mean()) if out_degree.size else 0.0,
        "out_degree_max": float(out_degree.max()) if out_degree.size else 0.0,
        "isolated_nodes": float((out_degree == 0).sum()),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build_all(
    processed_dir: Path,
    *,
    annotation_paths: Sequence[Path] = (),
    exercise_table_path: Path | None = None,
    prerequisite_threshold: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Build every applicable graph variant for an already-processed dataset.

    Reads ``sequences.npz``, ``concept_vocab.json`` and ``meta.json`` from
    ``processed_dir``, writes ``graph_<type>.npz`` next to them, and returns the
    per-variant summary statistics. The two expert variants are built only when
    the corresponding source file is supplied and present, so the same call
    works for the three benchmarks that ship no expert graph at all. Several
    annotation files are merged into one ``prerequisite_annotated`` graph.
    """
    meta = json.loads((processed_dir / "meta.json").read_text(encoding="utf-8"))
    concept_vocab: dict[str, int] = json.loads(
        (processed_dir / "concept_vocab.json").read_text(encoding="utf-8")
    )
    n_with_pad = int(meta["concept_vocab_size"])

    with np.load(processed_dir / "sequences.npz") as payload:
        concepts = payload["concepts"]
        mask = payload["mask"]

    variants: dict[str, np.ndarray] = {
        "dense": build_dense(n_with_pad),
        "transition": build_transition(concepts, mask, n_with_pad),
    }
    if exercise_table_path is not None and exercise_table_path.exists():
        variants["prerequisite"] = build_prerequisite(
            exercise_table_path, concept_vocab, n_with_pad
        )
    present = [path for path in annotation_paths if path.exists()]
    if present:
        variants["prerequisite_annotated"] = build_prerequisite_annotated(
            present, concept_vocab, n_with_pad, threshold=prerequisite_threshold
        )
    if len(variants) == 2:
        logger.info("no expert prerequisite file: only the dense and transition variants apply")

    summaries: dict[str, dict[str, float]] = {}
    for name, matrix in variants.items():
        np.savez_compressed(processed_dir / f"graph_{name}.npz", adjacency=matrix)
        summaries[name] = describe(matrix)
        logger.info("graph_%s: %s", name, summaries[name])

    (processed_dir / "graph_stats.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    return summaries


def load_graph(processed_dir: Path, graph_type: str) -> np.ndarray:
    """Load a previously built adjacency matrix."""
    if graph_type not in GRAPH_TYPES:
        raise ValueError(f"graph_type must be one of {GRAPH_TYPES}, got {graph_type!r}")
    path = processed_dir / f"graph_{graph_type}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Run: uv run python scripts/build_graph.py "
            f"--dataset {processed_dir.name}"
        )
    with np.load(path) as payload:
        return payload["adjacency"]


def graph_for_config(config: Any, processed_dir: Path) -> np.ndarray:
    """Resolve a config's ``model.graph`` block into an adjacency matrix.

    Lives here rather than in the training script so that ``train.py``,
    ``evaluate.py`` and the RQ2 sweep all read the same block the same way --
    a graph that differs between training and evaluation would invalidate the
    comparison without failing anything.

    Recognised keys under ``model.graph``:

    ``type``
        One of :data:`GRAPH_TYPES`.
    ``prune_threshold``
        Drop edges below this weight, then renormalise. This is the knob RQ2
        sweeps; ``0.0`` keeps the graph as built.
    ``symmetric``
        Treat edges as undirected by taking ``max(A, Aᵀ)`` before renormalising.
        Off by default: a prerequisite edge means "master this first", and
        symmetrising it discards exactly the direction the expert supplied.

    Raises:
        FileNotFoundError: If the variant was never built for this dataset.
        ValueError: On an unknown graph type.
    """
    section = dict(config.section("model").get("graph", {}))
    graph_type = str(section.get("type", "transition"))
    matrix = load_graph(Path(processed_dir), graph_type)

    if section.get("symmetric", False):
        matrix = row_normalise(np.maximum(matrix, matrix.T))
    threshold = float(section.get("prune_threshold", 0.0))
    if threshold > 0:
        matrix = prune(matrix, threshold)

    stats = describe(matrix)
    logger.info(
        "graph '%s' for %s: %s edges, density %.4f, %s isolated node(s) of %s",
        graph_type,
        Path(processed_dir).name,
        int(stats["n_edges"]),
        stats["density"],
        int(stats["isolated_nodes"]),
        int(stats["n_nodes"]),
    )
    return matrix
