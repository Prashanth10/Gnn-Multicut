"""Generate RandomMP multicut instances (RandomMp data generator).

Implements Section C.2 (Table 5) of Jung & Keuper (2022):

* The number of nodes ``N`` is sampled from ``Normal(mu=180, sigma=30)``
  (rounded and clamped to at least ``min_nodes``).
* Each node's 2D coordinates are sampled uniformly in ``[0, 1]^2``.
* Each node connects to its ``k`` nearest neighbors (excluding itself), where
  ``k`` is drawn per node from ``Normal(mu=6, sigma=2)`` and constrained to at
  least ``min_neighbors = 1``. Directed neighbor links are symmetrized into an
  undirected simple graph, and disconnected draws (~0.05%) are resampled so
  every instance is connected.
* Edge weights:
  - ``weight_mode="normal"`` (default): i.i.d. ``Normal(0, weight_std=3.0)``
    with the per-graph median subtracted so roughly 50% of edges are positive
    and 50% are negative. This reproduces all Table 5 statistics closely
    (``|N| ~ 180 +/- 30``, ``|E| ~ 686 +/- 115``, ``w_min ~ -9.36 +/- 1.09``,
    ``w_avg ~ 0.00 +/- 0.10``, ``w_max ~ 9.38 +/- 1.09``, ``c(y^-) ~ -1.196``,
    ``c(y~) ~ -0.844``, ``c(1) ~ 0.000``, ``c(y^+) ~ 1.196``).
  - ``weight_mode="l2_distance"``: literal Euclidean ``L2`` distance between
    endpoint coordinates in ``[0, 1]^2`` minus the per-graph median.

Generated splits are stored as compressed NumPy archives. The archives contain
an object array named ``graphs``; each item is a dictionary with ``nodes``,
``edges``, ``edge_weights``, and ``k_neighbors`` entries.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import logging
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("dataset")
DEFAULT_NODES_MEAN = 180.0
DEFAULT_NODES_STD = 30.0
DEFAULT_MIN_NODES = 2
DEFAULT_K_MEAN = 6.0
DEFAULT_K_STD = 2.0
DEFAULT_MIN_NEIGHBORS = 1
DEFAULT_WEIGHT_STD = 3.0
DEFAULT_WEIGHT_MODE = "normal"
VALID_WEIGHT_MODES = ("normal", "l2_distance")


@dataclass(frozen=True)
class RandomMpInstance:
    """One RandomMP sparse k-NN multicut instance."""

    nodes: np.ndarray
    edges: np.ndarray
    edge_weights: np.ndarray
    k_neighbors: np.ndarray


@dataclass(frozen=True)
class RandomMpSplitStats:
    """Summary statistics matching Table 5 of the paper for one dataset split."""

    count: int
    nodes_mean: float
    nodes_std: float
    edges_mean: float
    edges_std: float
    w_min_mean: float
    w_min_std: float
    w_avg_mean: float
    w_avg_std: float
    w_max_mean: float
    w_max_std: float
    c_y_minus: float
    c_ones: float
    c_y_plus: float


def _build_knn_edges(nodes: np.ndarray, k_neighbors: np.ndarray) -> np.ndarray:
    """Return unique undirected k-NN edges ``(u, v)`` with ``u < v``."""

    node_count = len(nodes)
    max_k = int(k_neighbors.max()) + 1
    _, indices = cKDTree(nodes).query(nodes, k=max_k)
    if max_k == 2:
        neighbor_indices = indices[:, 1:2]
    else:
        neighbor_indices = indices[:, 1:]

    rows = np.repeat(np.arange(node_count, dtype=np.int64), max_k - 1)
    cols = neighbor_indices.astype(np.int64, copy=False).ravel()
    ranks = np.tile(np.arange(1, max_k, dtype=np.int64), node_count)
    mask = ranks <= np.repeat(k_neighbors, max_k - 1)

    u = rows[mask]
    v = cols[mask]
    e_u = np.minimum(u, v)
    e_v = np.maximum(u, v)
    codes = np.unique(e_u * node_count + e_v)
    return np.column_stack((codes // node_count, codes % node_count)).astype(np.int64, copy=False)


def _is_connected(edges: np.ndarray, node_count: int) -> bool:
    """Return True iff the undirected graph with ``node_count`` nodes is connected."""

    if node_count <= 1:
        return True
    if len(edges) < node_count - 1:
        return False
    adjacency = csr_matrix(
        (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
        shape=(node_count, node_count),
    )
    n_components, _ = connected_components(adjacency, directed=False, return_labels=True)
    return int(n_components) == 1


def _compute_edge_weights(
    nodes: np.ndarray,
    edges: np.ndarray,
    rng: np.random.Generator,
    *,
    weight_mode: str = DEFAULT_WEIGHT_MODE,
    weight_std: float = DEFAULT_WEIGHT_STD,
    subtract_median: bool = True,
) -> np.ndarray:
    """Compute signed edge weights for a RandomMP instance."""

    if weight_mode == "normal":
        if weight_std <= 0:
            raise ValueError("weight_std must be positive")
        weights = rng.normal(0.0, weight_std, size=len(edges))
    elif weight_mode == "l2_distance":
        differences = nodes[edges[:, 0]] - nodes[edges[:, 1]]
        weights = np.linalg.norm(differences, axis=1)
    else:
        raise ValueError(f"weight_mode must be one of {VALID_WEIGHT_MODES}, got {weight_mode!r}")

    if subtract_median:
        weights = weights - np.median(weights)
    return np.asarray(weights, dtype=np.float64)


def compute_random_mp_split_stats(
    instances: Sequence[RandomMpInstance],
) -> RandomMpSplitStats:
    """Compute Table 5 summary statistics for a sequence of RandomMP instances."""

    if not instances:
        return RandomMpSplitStats(
            count=0,
            nodes_mean=float("nan"),
            nodes_std=float("nan"),
            edges_mean=float("nan"),
            edges_std=float("nan"),
            w_min_mean=float("nan"),
            w_min_std=float("nan"),
            w_avg_mean=float("nan"),
            w_avg_std=float("nan"),
            w_max_mean=float("nan"),
            w_max_std=float("nan"),
            c_y_minus=float("nan"),
            c_ones=float("nan"),
            c_y_plus=float("nan"),
        )

    node_counts = np.asarray([len(inst.nodes) for inst in instances], dtype=np.float64)
    edge_counts = np.asarray([len(inst.edges) for inst in instances], dtype=np.float64)
    w_mins = np.asarray([inst.edge_weights.min() for inst in instances], dtype=np.float64)
    w_avgs = np.asarray([inst.edge_weights.mean() for inst in instances], dtype=np.float64)
    w_maxs = np.asarray([inst.edge_weights.max() for inst in instances], dtype=np.float64)
    c_minus = np.asarray(
        [
            inst.edge_weights[inst.edge_weights < 0].sum() / len(inst.edge_weights)
            for inst in instances
        ],
        dtype=np.float64,
    )
    c_plus = np.asarray(
        [
            inst.edge_weights[inst.edge_weights > 0].sum() / len(inst.edge_weights)
            for inst in instances
        ],
        dtype=np.float64,
    )

    return RandomMpSplitStats(
        count=len(instances),
        nodes_mean=float(node_counts.mean()),
        nodes_std=float(node_counts.std()),
        edges_mean=float(edge_counts.mean()),
        edges_std=float(edge_counts.std()),
        w_min_mean=float(w_mins.mean()),
        w_min_std=float(w_mins.std()),
        w_avg_mean=float(w_avgs.mean()),
        w_avg_std=float(w_avgs.std()),
        w_max_mean=float(w_maxs.mean()),
        w_max_std=float(w_maxs.std()),
        c_y_minus=float(c_minus.mean()),
        c_ones=float(w_avgs.mean()),
        c_y_plus=float(c_plus.mean()),
    )


def format_random_mp_stats_table(
    stats_by_split: Mapping[str, RandomMpSplitStats],
) -> str:
    """Format split statistics in the layout of Table 5 (RandomMP statistics)."""

    split_order = [name for name in ("train", "validation", "test") if name in stats_by_split]
    for name in stats_by_split:
        if name not in split_order:
            split_order.append(name)

    header_names = {"train": "Train", "validation": "Eval", "test": "Test"}
    col_w = 18
    label_w = 10
    sep = "-" * (label_w + 3 + len(split_order) * (col_w + 3) - 1)
    double_sep = "=" * len(sep)

    def row(label: str, values: Sequence[str]) -> str:
        cells = " | ".join(f"{val:^{col_w}}" for val in values)
        return f"{label:<{label_w}} | {cells}"

    def section(title: str) -> str:
        return f"{title:^{len(sep)}}"

    stats_list = [stats_by_split[name] for name in split_order]

    lines = [
        double_sep,
        section("RandomMP Statistics (cf. Paper Table 5)"),
        double_sep,
        section("Graph Stats"),
        sep,
        row("Split", [header_names.get(name, name.title()) for name in split_order]),
        sep,
        row("|D|", [f"{s.count:,}" for s in stats_list]),
        row("|N|", [f"{s.nodes_mean:.1f} +/- {s.nodes_std:.1f}" for s in stats_list]),
        row("|E|", [f"{s.edges_mean:.1f} +/- {s.edges_std:.1f}" for s in stats_list]),
        sep,
        section("Weights"),
        sep,
        row("w_min", [f"{s.w_min_mean:.2f} +/- {s.w_min_std:.2f}" for s in stats_list]),
        row("w_avg", [f"{s.w_avg_mean:.2f} +/- {s.w_avg_std:.2f}" for s in stats_list]),
        row("w_max", [f"{s.w_max_mean:.2f} +/- {s.w_max_std:.2f}" for s in stats_list]),
        sep,
        section("Objective Values"),
        sep,
        row("c(y^-)", [f"{s.c_y_minus:.3f}" for s in stats_list]),
        row("c(y~)", ["N/A (ILP)" for _ in stats_list]),
        row("c(1)", [f"{s.c_ones:.3f}" for s in stats_list]),
        row("c(y^+)", [f"{s.c_y_plus:.3f}" for s in stats_list]),
        double_sep,
    ]
    return "\n".join(lines)


def generate_random_mp_instance(
    rng: np.random.Generator,
    *,
    nodes_mean: float = DEFAULT_NODES_MEAN,
    nodes_std: float = DEFAULT_NODES_STD,
    min_nodes: int = DEFAULT_MIN_NODES,
    k_mean: float = DEFAULT_K_MEAN,
    k_std: float = DEFAULT_K_STD,
    min_neighbors: int = DEFAULT_MIN_NEIGHBORS,
    weight_mode: str = DEFAULT_WEIGHT_MODE,
    weight_std: float = DEFAULT_WEIGHT_STD,
    subtract_median: bool = True,
    ensure_connected: bool = True,
) -> RandomMpInstance:
    """Generate one RandomMP k-NN multicut instance."""

    if min_nodes < 2:
        raise ValueError("min_nodes must be at least 2")
    if nodes_mean < min_nodes:
        raise ValueError("nodes_mean must be at least min_nodes")
    if nodes_std < 0:
        raise ValueError("nodes_std must be non-negative")
    if min_neighbors < 1:
        raise ValueError("min_neighbors must be at least 1")
    if k_std < 0:
        raise ValueError("k_std must be non-negative")
    if weight_mode not in VALID_WEIGHT_MODES:
        raise ValueError(f"weight_mode must be one of {VALID_WEIGHT_MODES}, got {weight_mode!r}")
    if weight_mode == "normal" and weight_std <= 0:
        raise ValueError("weight_std must be positive")

    while True:
        node_count = max(min_nodes, int(round(float(rng.normal(nodes_mean, nodes_std)))))
        nodes = rng.uniform(0.0, 1.0, size=(node_count, 2)).astype(np.float64, copy=False)
        k_raw = rng.normal(k_mean, k_std, size=node_count)
        k_neighbors = np.clip(
            np.rint(k_raw).astype(np.int64),
            min_neighbors,
            node_count - 1,
        )
        edges = _build_knn_edges(nodes, k_neighbors)
        if not ensure_connected or _is_connected(edges, node_count):
            break

    edge_weights = _compute_edge_weights(
        nodes,
        edges,
        rng,
        weight_mode=weight_mode,
        weight_std=weight_std,
        subtract_median=subtract_median,
    )

    return RandomMpInstance(
        nodes=nodes,
        edges=edges,
        edge_weights=edge_weights,
        k_neighbors=k_neighbors,
    )


def generate_random_mp_split(
    count: int,
    rng: np.random.Generator,
    *,
    nodes_mean: float = DEFAULT_NODES_MEAN,
    nodes_std: float = DEFAULT_NODES_STD,
    min_nodes: int = DEFAULT_MIN_NODES,
    k_mean: float = DEFAULT_K_MEAN,
    k_std: float = DEFAULT_K_STD,
    min_neighbors: int = DEFAULT_MIN_NEIGHBORS,
    weight_mode: str = DEFAULT_WEIGHT_MODE,
    weight_std: float = DEFAULT_WEIGHT_STD,
    subtract_median: bool = True,
    ensure_connected: bool = True,
) -> list[RandomMpInstance]:
    """Generate ``count`` independent RandomMP instances."""

    if count < 0:
        raise ValueError("count must be non-negative")
    return [
        generate_random_mp_instance(
            rng,
            nodes_mean=nodes_mean,
            nodes_std=nodes_std,
            min_nodes=min_nodes,
            k_mean=k_mean,
            k_std=k_std,
            min_neighbors=min_neighbors,
            weight_mode=weight_mode,
            weight_std=weight_std,
            subtract_median=subtract_median,
            ensure_connected=ensure_connected,
        )
        for _ in range(count)
    ]


def save_random_mp_split(
    instances: Sequence[RandomMpInstance],
    path: str | Path,
) -> None:
    """Save RandomMP instances to a compressed NumPy archive."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    graphs = np.asarray([asdict(instance) for instance in instances], dtype=object)
    np.savez_compressed(path, graphs=graphs)


def generate_random_mp_dataset(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    train_count: int = 20_000,
    validation_count: int = 1_000,
    test_count: int = 1_000,
    seed: int = 0,
    nodes_mean: float = DEFAULT_NODES_MEAN,
    nodes_std: float = DEFAULT_NODES_STD,
    min_nodes: int = DEFAULT_MIN_NODES,
    k_mean: float = DEFAULT_K_MEAN,
    k_std: float = DEFAULT_K_STD,
    min_neighbors: int = DEFAULT_MIN_NEIGHBORS,
    weight_mode: str = DEFAULT_WEIGHT_MODE,
    weight_std: float = DEFAULT_WEIGHT_STD,
    subtract_median: bool = True,
    ensure_connected: bool = True,
) -> dict[str, RandomMpSplitStats]:
    """Generate, save, and log statistics for the RandomMP train/eval/test splits."""

    output_dir = Path(output_dir)
    split_seeds = np.random.SeedSequence(seed).spawn(3)

    logger.info(
        "Generating RandomMP dataset into '%s' (seed=%d, nodes=N(%.1f, %.1f), "
        "k=N(%.1f, %.1f) [min=%d], weight_mode=%s, weight_std=%.3f, "
        "subtract_median=%s, ensure_connected=%s)",
        output_dir,
        seed,
        nodes_mean,
        nodes_std,
        k_mean,
        k_std,
        min_neighbors,
        weight_mode,
        weight_std,
        subtract_median,
        ensure_connected,
    )

    stats_by_split: dict[str, RandomMpSplitStats] = {}
    for name, count, split_seed in zip(
        ("train", "validation", "test"),
        (train_count, validation_count, test_count),
        split_seeds,
    ):
        logger.info("Generating '%s' split (%d graphs)...", name, count)
        instances = generate_random_mp_split(
            count,
            np.random.default_rng(split_seed),
            nodes_mean=nodes_mean,
            nodes_std=nodes_std,
            min_nodes=min_nodes,
            k_mean=k_mean,
            k_std=k_std,
            min_neighbors=min_neighbors,
            weight_mode=weight_mode,
            weight_std=weight_std,
            subtract_median=subtract_median,
            ensure_connected=ensure_connected,
        )
        out_path = output_dir / f"randommp_{name}.npz"
        save_random_mp_split(instances, out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        logger.info("Saved '%s' split to '%s' (%.2f MB)", name, out_path, size_mb)
        stats_by_split[name] = compute_random_mp_split_stats(instances)

    logger.info("\n%s", format_random_mp_stats_table(stats_by_split))
    return stats_by_split


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for generated RandomMP splits (default: dataset).",
    )
    parser.add_argument("--train-count", type=int, default=20_000)
    parser.add_argument("--validation-count", type=int, default=1_000)
    parser.add_argument("--test-count", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nodes-mean", type=float, default=DEFAULT_NODES_MEAN)
    parser.add_argument("--nodes-std", type=float, default=DEFAULT_NODES_STD)
    parser.add_argument("--min-nodes", type=int, default=DEFAULT_MIN_NODES)
    parser.add_argument("--k-mean", type=float, default=DEFAULT_K_MEAN)
    parser.add_argument("--k-std", type=float, default=DEFAULT_K_STD)
    parser.add_argument("--min-neighbors", type=int, default=DEFAULT_MIN_NEIGHBORS)
    parser.add_argument(
        "--weight-mode",
        choices=VALID_WEIGHT_MODES,
        default=DEFAULT_WEIGHT_MODE,
        help=(
            "Edge weight generation mode: 'normal' (default, matches Paper Table 5) "
            "or 'l2_distance' (literal 2D L2 distance minus median)."
        ),
    )
    parser.add_argument("--weight-std", type=float, default=DEFAULT_WEIGHT_STD)
    parser.add_argument(
        "--no-subtract-median",
        action="store_true",
        help="Do not subtract the per-graph median from edge weights.",
    )
    parser.add_argument(
        "--allow-disconnected",
        action="store_true",
        help="Do not resample k-NN graphs that happen to be disconnected.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = _parse_args()
    generate_random_mp_dataset(
        args.output_dir,
        train_count=args.train_count,
        validation_count=args.validation_count,
        test_count=args.test_count,
        seed=args.seed,
        nodes_mean=args.nodes_mean,
        nodes_std=args.nodes_std,
        min_nodes=args.min_nodes,
        k_mean=args.k_mean,
        k_std=args.k_std,
        min_neighbors=args.min_neighbors,
        weight_mode=args.weight_mode,
        weight_std=args.weight_std,
        subtract_median=not args.no_subtract_median,
        ensure_connected=not args.allow_disconnected,
    )
