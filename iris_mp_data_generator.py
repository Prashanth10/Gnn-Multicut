"""Generate IrisMP multicut instances (IrisMp data generator).

Each instance is a complete graph whose nodes are Iris samples restricted to
two randomly selected features (scaled to ``[-1, 1]`` per feature by default to
match Table 4 of Jung & Keuper, 2022). Edge weights are computed as

    logit(clip(exp(-||x_i - x_j||^2 / (2 * sigma^2)), clip_eps, 1 - clip_eps)).

For a complete graph, the cycle-consistency constraints can be represented by
the triangles. Generated splits are stored as compressed NumPy archives. The
archives contain an object array named ``graphs``; each item is a dictionary
with ``nodes``, ``edges``, ``edge_weights``, ``triangles``, ``dimensions``, and
``sample_indices`` entries.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import logging
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.datasets import load_iris


logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("dataset")
DEFAULT_SIGMA = 0.6
DEFAULT_CLIP_EPS = 0.01
DEFAULT_MIN_NODES = 16
DEFAULT_MAX_NODES = 24


@dataclass(frozen=True)
class IrisMpInstance:
    """One IrisMP complete-graph multicut instance."""

    nodes: np.ndarray
    edges: np.ndarray
    edge_weights: np.ndarray
    triangles: np.ndarray
    dimensions: np.ndarray
    sample_indices: np.ndarray


@dataclass(frozen=True)
class IrisMpSplitStats:
    """Summary statistics matching Table 4 of the paper for one dataset split."""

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


def _scale_iris_features(data: np.ndarray) -> np.ndarray:
    """Min-max scale each feature column to ``[-1, 1]``."""

    col_min = data.min(axis=0)
    col_max = data.max(axis=0)
    span = col_max - col_min
    if np.any(span == 0):
        raise ValueError("cannot scale constant feature column to [-1, 1]")
    return 2.0 * (data - col_min) / span - 1.0


def _complete_graph_edges(node_count: int) -> np.ndarray:
    """Return all undirected edges ``(u, v)`` with ``u < v``."""

    return np.asarray(
        [(u, v) for u in range(node_count) for v in range(u + 1, node_count)],
        dtype=np.int64,
    )


def _triangle_edge_indices(edges: np.ndarray, node_count: int) -> np.ndarray:
    """Return triangle constraints as triples of edge indices."""

    edge_lookup = {tuple(edge): index for index, edge in enumerate(edges.tolist())}
    triangles = []
    for u in range(node_count):
        for v in range(u + 1, node_count):
            for w in range(v + 1, node_count):
                triangles.append(
                    (
                        edge_lookup[(u, v)],
                        edge_lookup[(u, w)],
                        edge_lookup[(v, w)],
                    )
                )
    return np.asarray(triangles, dtype=np.int64)


def _logit_similarity(
    distances: np.ndarray,
    sigma: float,
    *,
    clip_eps: float = DEFAULT_CLIP_EPS,
) -> np.ndarray:
    """Convert Euclidean distances to clipped Gaussian-kernel logit weights."""

    if not 0.0 < clip_eps < 0.5:
        raise ValueError("clip_eps must be in (0, 0.5)")
    similarities = np.exp(-(distances**2) / (2.0 * sigma**2))
    similarities = np.clip(similarities, clip_eps, 1.0 - clip_eps)
    return np.log(similarities / (1.0 - similarities))


def compute_iris_mp_split_stats(instances: Sequence[IrisMpInstance]) -> IrisMpSplitStats:
    """Compute Table 4 summary statistics for a sequence of IrisMP instances."""

    if not instances:
        return IrisMpSplitStats(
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
        [inst.edge_weights[inst.edge_weights < 0].sum() / len(inst.edge_weights) for inst in instances],
        dtype=np.float64,
    )
    c_plus = np.asarray(
        [inst.edge_weights[inst.edge_weights > 0].sum() / len(inst.edge_weights) for inst in instances],
        dtype=np.float64,
    )

    return IrisMpSplitStats(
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


def format_iris_mp_stats_table(stats_by_split: Mapping[str, IrisMpSplitStats]) -> str:
    """Format split statistics in the layout of Table 4 (IrisMP statistics)."""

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
        section("IrisMP Statistics (cf. Paper Table 4)"),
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


def generate_iris_mp_instance(
    data: np.ndarray,
    rng: np.random.Generator,
    *,
    sigma: float = DEFAULT_SIGMA,
    clip_eps: float = DEFAULT_CLIP_EPS,
    min_nodes: int = DEFAULT_MIN_NODES,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> IrisMpInstance:
    """Generate one IrisMP instance from an Iris feature matrix."""

    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("data must be a 2-D array with at least two features")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if not 1 <= min_nodes <= max_nodes <= len(data):
        raise ValueError("node bounds must satisfy 1 <= min_nodes <= max_nodes <= len(data)")

    dimensions = np.sort(rng.choice(data.shape[1], size=2, replace=False))
    node_count = int(rng.integers(min_nodes, max_nodes + 1))
    sample_indices = rng.choice(len(data), size=node_count, replace=False)
    nodes = np.asarray(data[sample_indices][:, dimensions], dtype=np.float64)

    edges = _complete_graph_edges(node_count)
    differences = nodes[edges[:, 0]] - nodes[edges[:, 1]]
    distances = np.linalg.norm(differences, axis=1)

    return IrisMpInstance(
        nodes=nodes,
        edges=edges,
        edge_weights=_logit_similarity(distances, sigma, clip_eps=clip_eps),
        triangles=_triangle_edge_indices(edges, node_count),
        dimensions=dimensions.astype(np.int64),
        sample_indices=np.asarray(sample_indices, dtype=np.int64),
    )


def generate_iris_mp_split(
    count: int,
    rng: np.random.Generator,
    *,
    data: np.ndarray | None = None,
    scale_features: bool = True,
    sigma: float = DEFAULT_SIGMA,
    clip_eps: float = DEFAULT_CLIP_EPS,
    min_nodes: int = DEFAULT_MIN_NODES,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> list[IrisMpInstance]:
    """Generate ``count`` independent IrisMP instances."""

    if count < 0:
        raise ValueError("count must be non-negative")
    if data is None:
        data = load_iris().data
        if scale_features:
            data = _scale_iris_features(data)
    return [
        generate_iris_mp_instance(
            data,
            rng,
            sigma=sigma,
            clip_eps=clip_eps,
            min_nodes=min_nodes,
            max_nodes=max_nodes,
        )
        for _ in range(count)
    ]


def save_iris_mp_split(instances: Sequence[IrisMpInstance], path: str | Path) -> None:
    """Save IrisMP instances to a compressed NumPy archive."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    graphs = np.asarray([asdict(instance) for instance in instances], dtype=object)
    np.savez_compressed(path, graphs=graphs)


def generate_iris_mp_dataset(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    train_count: int = 20_000,
    validation_count: int = 1_000,
    test_count: int = 1_000,
    seed: int = 0,
    sigma: float = DEFAULT_SIGMA,
    clip_eps: float = DEFAULT_CLIP_EPS,
    scale_features: bool = True,
    min_nodes: int = DEFAULT_MIN_NODES,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> dict[str, IrisMpSplitStats]:
    """Generate, save, and log statistics for the IrisMP train/eval/test splits."""

    output_dir = Path(output_dir)
    split_seeds = np.random.SeedSequence(seed).spawn(3)
    data = load_iris().data
    if scale_features:
        data = _scale_iris_features(data)

    logger.info(
        "Generating IrisMP dataset into '%s' (seed=%d, sigma=%.3f, clip_eps=%g, scale_features=%s, nodes=[%d, %d])",
        output_dir,
        seed,
        sigma,
        clip_eps,
        scale_features,
        min_nodes,
        max_nodes,
    )

    stats_by_split: dict[str, IrisMpSplitStats] = {}
    for name, count, split_seed in zip(
        ("train", "validation", "test"),
        (train_count, validation_count, test_count),
        split_seeds,
    ):
        logger.info("Generating '%s' split (%d graphs)...", name, count)
        instances = generate_iris_mp_split(
            count,
            np.random.default_rng(split_seed),
            data=data,
            scale_features=False,
            sigma=sigma,
            clip_eps=clip_eps,
            min_nodes=min_nodes,
            max_nodes=max_nodes,
        )
        out_path = output_dir / f"irismp_{name}.npz"
        save_iris_mp_split(instances, out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        logger.info("Saved '%s' split to '%s' (%.2f MB)", name, out_path, size_mb)
        stats_by_split[name] = compute_iris_mp_split_stats(instances)

    logger.info("\n%s", format_iris_mp_stats_table(stats_by_split))
    return stats_by_split


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for generated IrisMP splits (default: dataset).",
    )
    parser.add_argument("--train-count", type=int, default=20_000)
    parser.add_argument("--validation-count", type=int, default=1_000)
    parser.add_argument("--test-count", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--clip-eps", type=float, default=DEFAULT_CLIP_EPS)
    parser.add_argument(
        "--no-scale-features",
        action="store_true",
        help="Use raw Iris feature values instead of scaling each feature to [-1, 1].",
    )
    parser.add_argument("--min-nodes", type=int, default=DEFAULT_MIN_NODES)
    parser.add_argument("--max-nodes", type=int, default=DEFAULT_MAX_NODES)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = _parse_args()
    generate_iris_mp_dataset(
        args.output_dir,
        train_count=args.train_count,
        validation_count=args.validation_count,
        test_count=args.test_count,
        seed=args.seed,
        sigma=args.sigma,
        clip_eps=args.clip_eps,
        scale_features=not args.no_scale_features,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
    )
