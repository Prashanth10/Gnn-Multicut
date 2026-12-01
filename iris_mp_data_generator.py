"""Generate IrisMP multicut instances (IrisMp data generator).

Each instance is a complete graph whose nodes are Iris samples restricted to
two randomly selected features. Edge weights are computed as

    logit(exp(-||x_i - x_j||^2 / (2 * sigma^2))).

For a complete graph, the cycle-consistency constraints can be represented by
the triangles. Generated splits are stored as compressed NumPy archives. The
archives contain an object array named ``graphs``; each item is a dictionary
with ``nodes``, ``edges``, ``edge_weights``, ``triangles``, ``dimensions``, and
``sample_indices`` entries.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.datasets import load_iris


DEFAULT_OUTPUT_DIR = Path("dataset")
DEFAULT_SIGMA = 0.6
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


def _logit_similarity(distances: np.ndarray, sigma: float) -> np.ndarray:
    """Convert Euclidean distances to Gaussian-kernel logit weights."""

    similarities = np.exp(-(distances**2) / (2.0 * sigma**2))
    similarities = np.clip(similarities, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
    return np.log(similarities / (1.0 - similarities))


def generate_iris_mp_instance(
    data: np.ndarray,
    rng: np.random.Generator,
    *,
    sigma: float = DEFAULT_SIGMA,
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
        edge_weights=_logit_similarity(distances, sigma),
        triangles=_triangle_edge_indices(edges, node_count),
        dimensions=dimensions.astype(np.int64),
        sample_indices=np.asarray(sample_indices, dtype=np.int64),
    )


def generate_iris_mp_split(
    count: int,
    rng: np.random.Generator,
    *,
    data: np.ndarray | None = None,
    sigma: float = DEFAULT_SIGMA,
    min_nodes: int = DEFAULT_MIN_NODES,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> list[IrisMpInstance]:
    """Generate ``count`` independent IrisMP instances."""

    if count < 0:
        raise ValueError("count must be non-negative")
    if data is None:
        data = load_iris().data
    return [
        generate_iris_mp_instance(
            data,
            rng,
            sigma=sigma,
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
    min_nodes: int = DEFAULT_MIN_NODES,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> None:
    """Generate and save the IrisMP train, validation, and test splits."""

    output_dir = Path(output_dir)
    split_seeds = np.random.SeedSequence(seed).spawn(3)
    data = load_iris().data
    for name, count, split_seed in zip(
        ("train", "validation", "test"),
        (train_count, validation_count, test_count),
        split_seeds,
    ):
        instances = generate_iris_mp_split(
            count,
            np.random.default_rng(split_seed),
            data=data,
            sigma=sigma,
            min_nodes=min_nodes,
            max_nodes=max_nodes,
        )
        save_iris_mp_split(instances, output_dir / f"irismp_{name}.npz")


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
    parser.add_argument("--min-nodes", type=int, default=DEFAULT_MIN_NODES)
    parser.add_argument("--max-nodes", type=int, default=DEFAULT_MAX_NODES)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    generate_iris_mp_dataset(
        args.output_dir,
        train_count=args.train_count,
        validation_count=args.validation_count,
        test_count=args.test_count,
        seed=args.seed,
        sigma=args.sigma,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
    )
