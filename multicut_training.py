"""Section 3.1 Supervised Training Pipeline for the Multicut Neural Network.

Implements the complete training procedure from pages 8-10 (Training, Cycle
Consistency Loss, and Training Datasets, stopping before Section 4 Experiments)
together with the training hyperparameters and alpha schedule from Appendix E & H
(pgs 24 & 31) of Jung & Keuper (2022):
    "Learning to solve Minimum Cost Multicuts efficiently using Edge-Weighted
    Graph Convolutional Neural Networks" (arXiv:2204.01366v1).

Pipeline overview:
    1. **Dataset loading & ground-truth preparation** (:class:`MulticutDataset`):
       Loads IrisMP / RandomMP ``.npz`` splits (produced by
       ``iris_mp_data_generator.py`` and ``random_mp_data_generator.py``).
       Uses stored exact optimal solutions ``y_tilde`` (``optimal_solution``)
       when available or solves them via :mod:`multicut_ilp_solver`, and caches
       chordless cycles ``cc(G, l)`` lazily or eagerly per graph (reusing IrisMP
       ``triangles`` directly when ``l == 3``).
    2. **Model & Batch Normalization** (:class:`multicut_neural_network.MulticutNeuralNetwork`):
       Trains ``GCN_W_BN`` + bidirectional ``NodeToEdgeMapping`` + 2-layer 256-unit
       ``EdgeClassifierMLP`` (with BatchNorm1d enabled by default per pg 9).
    3. **Loss & Alpha Schedule** (:mod:`multicut_losses`):
       Minimizes ``L = L_BCE + L_CCL`` where ``L_BCE`` supervises against optimal
       edge labels ``y_tilde`` and ``L_CCL`` (Formula 9) penalizes chordless cycles
       of length ``<= l`` cut once (``y_hat_e >= 0.5``), with piecewise linear
       ``alpha`` scheduling (Appendix H: BCE warmup -> linear ramp -> plateau).
    4. **Optimization & Evaluation** (:class:`MulticutTrainer`, :func:`evaluate_model`):
       Optimizes with Adam (``lr=1e-3``, ``weight_decay=5e-4``, ``betas=(0.9, 0.999)``)
       and batch size 200 (Appendix E/H). Evaluates with connected-component
       rounding ``f_r`` enabled to track validation BCE/CCL losses, raw feasibility
       ratio (Fig. 6a), optimal solution ratio (Fig. 6b), and optimal objective
       ratio ``m = max(0, w(y) / w(y_tilde))`` (pg 10, Figs. 5c, 6c, 12, 17c),
       checkpointing the best model by validation objective ratio after rounding.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import logging
from pathlib import Path
import time
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from edge_representation_gcn import (
    DEFAULT_HIDDEN_DIM,
    DEFAULT_IRIS_DEPTH,
    DEFAULT_RANDOM_DEPTH,
    MulticutGraph,
    batch_multicut_graphs,
    graph_from_dict,
)
from multicut_ilp_solver import (
    compute_multicut_objective,
    compute_optimal_objective_ratio,
    solve_graph_dicts_parallel,
)
from multicut_losses import (
    AlphaSchedule,
    DEFAULT_CUT_THRESHOLD,
    DEFAULT_IRIS_ALPHA,
    DEFAULT_IRIS_MAX_CYCLE_LENGTH,
    DEFAULT_RANDOM_ALPHA,
    DEFAULT_RANDOM_MAX_CYCLE_LENGTH,
    MulticutLoss,
    batch_chordless_cycles,
    extract_chordless_cycles,
)
from multicut_neural_network import (
    DEFAULT_MLP_HIDDEN_DIMS,
    MulticutNeuralNetwork,
)


logger = logging.getLogger(__name__)

# Paper optimizer & batching hyperparameters (Appendix E & H, pgs 24 & 31)
DEFAULT_BATCH_SIZE: int = 200
DEFAULT_LEARNING_RATE: float = 1e-3
DEFAULT_WEIGHT_DECAY: float = 5e-4
DEFAULT_ADAM_BETAS: tuple[float, float] = (0.9, 0.999)

# Paper Appendix H RandomMP training schedule (pg 31)
DEFAULT_RANDOM_TOTAL_INSTANCES: int = 3_150_000
DEFAULT_RANDOM_CCL_START_INSTANCES: int = 3_000_000
DEFAULT_RANDOM_CCL_RAMP_INSTANCES: int = 100_000

PresetName = Literal["irismp", "randommp"]


@dataclass
class TrainingSample:
    """One supervised multicut graph instance ``(G, w, y_tilde, cc(G, l))``."""

    graph: MulticutGraph
    edge_labels: Tensor
    optimal_cost: float
    chordless_cycles: dict[int, Tensor] | None = None
    cached_max_cycle_length: int | None = None
    precomputed_triangles: np.ndarray | None = None

    def ensure_cycles(self, max_cycle_length: int) -> dict[int, Tensor]:
        """Return cached chordless cycles ``cc(G, l)``, computing them if needed."""

        if (
            self.chordless_cycles is not None
            and self.cached_max_cycle_length is not None
            and self.cached_max_cycle_length >= max_cycle_length
        ):
            return {
                k: v for k, v in self.chordless_cycles.items() if k <= max_cycle_length
            }
        if self.graph.undirected_edges is None:
            raise ValueError("graph.undirected_edges is required to extract chordless cycles.")
        self.chordless_cycles = extract_chordless_cycles(
            self.graph.num_nodes,
            self.graph.undirected_edges,
            max_cycle_length,
            precomputed_triangles=self.precomputed_triangles,
            device=self.graph.edge_index.device,
        )
        self.cached_max_cycle_length = max_cycle_length
        return self.chordless_cycles


@dataclass(frozen=True)
class TrainingBatch:
    """Batched disjoint-union multicut graphs with ground-truth labels and cycles."""

    graph: MulticutGraph
    edge_labels: Tensor
    edge_counts: tuple[int, ...]
    optimal_costs: tuple[float, ...]
    chordless_cycles: dict[int, Tensor] | None
    num_graphs: int

    def to(self, device: torch.device | str) -> TrainingBatch:
        """Move all tensors in this batch to ``device``."""

        dev = torch.device(device)
        moved_graph = MulticutGraph(
            num_nodes=self.graph.num_nodes,
            edge_index=self.graph.edge_index.to(dev),
            edge_weights=self.graph.edge_weights.to(dev),
            undirected_edges=(
                self.graph.undirected_edges.to(dev)
                if self.graph.undirected_edges is not None
                else None
            ),
            undirected_edge_weights=(
                self.graph.undirected_edge_weights.to(dev)
                if self.graph.undirected_edge_weights is not None
                else None
            ),
            batch=self.graph.batch.to(dev) if self.graph.batch is not None else None,
        )
        moved_cycles = (
            {k: v.to(dev) for k, v in self.chordless_cycles.items()}
            if self.chordless_cycles is not None
            else None
        )
        return TrainingBatch(
            graph=moved_graph,
            edge_labels=self.edge_labels.to(dev),
            edge_counts=self.edge_counts,
            optimal_costs=self.optimal_costs,
            chordless_cycles=moved_cycles,
            num_graphs=self.num_graphs,
        )


def collate_training_samples(
    samples: Sequence[TrainingSample],
    *,
    include_cycles: bool = False,
    max_cycle_length: int | None = None,
) -> TrainingBatch:
    """Combine a sequence of :class:`TrainingSample` into one :class:`TrainingBatch`."""

    if not samples:
        raise ValueError("Cannot collate an empty sequence of TrainingSample")

    batched_graph = batch_multicut_graphs([s.graph for s in samples])
    edge_labels = torch.cat([s.edge_labels for s in samples], dim=0)
    edge_counts = tuple(int(s.edge_labels.shape[0]) for s in samples)
    optimal_costs = tuple(float(s.optimal_cost) for s in samples)

    batched_cycles: dict[int, Tensor] | None = None
    if include_cycles:
        if max_cycle_length is None:
            if any(s.chordless_cycles is None for s in samples):
                raise ValueError(
                    "max_cycle_length must be provided when include_cycles=True and "
                    "not all samples have precomputed chordless_cycles."
                )
            cycle_dicts = [s.chordless_cycles for s in samples]  # type: ignore[misc]
        else:
            cycle_dicts = [s.ensure_cycles(max_cycle_length) for s in samples]
        batched_cycles = batch_chordless_cycles(
            cycle_dicts,  # type: ignore[arg-type]
            edge_counts,
            device=batched_graph.edge_index.device,
        )

    return TrainingBatch(
        graph=batched_graph,
        edge_labels=edge_labels,
        edge_counts=edge_counts,
        optimal_costs=optimal_costs,
        chordless_cycles=batched_cycles,
        num_graphs=len(samples),
    )


def _extract_ground_truth_labels(graph_dict: Mapping[str, Any]) -> np.ndarray | None:
    """Return optimal binary edge labels ``y_tilde`` from a graph dict if present."""

    for key in ("optimal_solution", "y_opt", "edge_labels"):
        if key in graph_dict and graph_dict[key] is not None:
            return np.asarray(graph_dict[key], dtype=np.float32)
    return None


def sample_from_dict(
    graph_dict: Mapping[str, Any],
    *,
    dtype: torch.dtype = torch.float32,
    max_cycle_length: int | None = None,
    precompute_cycles: bool = False,
) -> TrainingSample:
    """Build a :class:`TrainingSample` from an annotated IrisMP/RandomMP dictionary."""

    labels_np = _extract_ground_truth_labels(graph_dict)
    if labels_np is None:
        raise KeyError(
            "Graph dictionary is missing ground-truth optimal solution "
            "('optimal_solution', 'y_opt', or 'edge_labels'). "
            "Run multicut_ilp_solver.py on the dataset or set solve_missing_ilp=True."
        )

    graph = graph_from_dict(graph_dict, dtype=dtype)
    assert graph.undirected_edges is not None
    assert graph.undirected_edge_weights is not None
    if labels_np.shape != (graph.undirected_edges.shape[0],):
        raise ValueError(
            f"Ground-truth label shape {labels_np.shape} does not match "
            f"|E|={graph.undirected_edges.shape[0]}"
        )

    edge_labels = torch.as_tensor(labels_np, dtype=dtype)
    if "optimal_cost" in graph_dict and graph_dict["optimal_cost"] is not None:
        optimal_cost = float(graph_dict["optimal_cost"])
    else:
        optimal_cost = compute_multicut_objective(
            np.asarray(graph_dict["edge_weights"], dtype=np.float64),
            labels_np,
        )

    precomputed_triangles = (
        np.asarray(graph_dict["triangles"], dtype=np.int64)
        if "triangles" in graph_dict and graph_dict["triangles"] is not None
        else None
    )

    sample = TrainingSample(
        graph=graph,
        edge_labels=edge_labels,
        optimal_cost=optimal_cost,
        chordless_cycles=None,
        precomputed_triangles=precomputed_triangles,
    )
    if precompute_cycles and max_cycle_length is not None:
        sample.ensure_cycles(max_cycle_length)
    return sample


class MulticutDataset(Dataset[TrainingSample]):
    """In-memory PyTorch dataset of supervised multicut instances ``(G, w, y_tilde)``."""

    def __init__(
        self,
        samples: Sequence[TrainingSample],
        *,
        max_cycle_length: int | None = None,
    ) -> None:
        self.samples: list[TrainingSample] = list(samples)
        self.max_cycle_length = max_cycle_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> TrainingSample:
        return self.samples[index]

    def precompute_chordless_cycles(
        self,
        max_cycle_length: int | None = None,
    ) -> None:
        """Eagerly extract and cache ``cc(G, l)`` for all graphs in the dataset."""

        length = max_cycle_length if max_cycle_length is not None else self.max_cycle_length
        if length is None:
            raise ValueError("max_cycle_length must be specified to precompute cycles.")
        t0 = time.perf_counter()
        total_cycles = 0
        for sample in self.samples:
            cycles = sample.ensure_cycles(length)
            total_cycles += sum(int(t.shape[0]) for t in cycles.values())
        logger.info(
            "[Dataset] Precomputed cc(G, l=%d) for %d graph(s): total_cycles=%d in %.2fs",
            length,
            len(self.samples),
            total_cycles,
            time.perf_counter() - t0,
        )

    @classmethod
    def from_graph_dicts(
        cls,
        graph_dicts: Sequence[Mapping[str, Any]],
        *,
        max_cycle_length: int | None = None,
        precompute_cycles: bool = False,
        solve_missing_ilp: bool = True,
        ilp_workers: int | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> MulticutDataset:
        """Construct a :class:`MulticutDataset` from raw IrisMP/RandomMP dicts."""

        missing = sum(1 for item in graph_dicts if _extract_ground_truth_labels(item) is None)
        if missing > 0:
            if not solve_missing_ilp:
                raise KeyError(
                    f"{missing}/{len(graph_dicts)} graphs are missing optimal_solution. "
                    "Pass solve_missing_ilp=True or pre-annotate with multicut_ilp_solver.py."
                )
            logger.info(
                "[Dataset] Solving exact optimal solutions y_tilde via cutting-plane ILP "
                "for %d/%d unannotated graph(s)...",
                missing,
                len(graph_dicts),
            )
            prepared_dicts: Sequence[Mapping[str, Any]] = solve_graph_dicts_parallel(
                graph_dicts,
                num_workers=ilp_workers,
                overwrite_existing=False,
            )
        else:
            prepared_dicts = graph_dicts

        samples = [
            sample_from_dict(
                item,
                dtype=dtype,
                max_cycle_length=max_cycle_length,
                precompute_cycles=precompute_cycles,
            )
            for item in prepared_dicts
        ]
        return cls(samples, max_cycle_length=max_cycle_length)

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        limit: int | None = None,
        max_cycle_length: int | None = None,
        precompute_cycles: bool = False,
        solve_missing_ilp: bool = True,
        ilp_workers: int | None = None,
        cache_annotated_path: str | Path | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> MulticutDataset:
        """Load a supervised :class:`MulticutDataset` from an ``.npz`` split.

        If ``cache_annotated_path`` already exists, loads from it directly; if
        not and missing ILP solutions are solved, saves the annotated graphs to
        ``cache_annotated_path`` so future runs skip ILP solving.
        """

        src_path = Path(path)
        cache_path = Path(cache_annotated_path) if cache_annotated_path is not None else None
        load_path = cache_path if (cache_path is not None and cache_path.exists()) else src_path

        with np.load(load_path, allow_pickle=True) as archive:
            raw_graphs = archive["graphs"]
            if limit is not None:
                raw_graphs = raw_graphs[:limit]
            graph_list = list(raw_graphs)

        missing = sum(1 for item in graph_list if _extract_ground_truth_labels(item) is None)
        if missing > 0:
            if not solve_missing_ilp:
                raise KeyError(
                    f"'{load_path}' has {missing}/{len(graph_list)} graphs without "
                    "optimal_solution. Annotate it with multicut_ilp_solver.py or "
                    "pass solve_missing_ilp=True."
                )
            logger.info(
                "[Dataset] '%s': solving exact ILP optimal solutions for %d/%d graph(s)...",
                load_path,
                missing,
                len(graph_list),
            )
            graph_list = solve_graph_dicts_parallel(
                graph_list,
                num_workers=ilp_workers,
                overwrite_existing=False,
            )
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cache_path, graphs=np.asarray(graph_list, dtype=object)
                )
                logger.info(
                    "[Dataset] Cached %d ILP-annotated graph(s) to '%s'",
                    len(graph_list),
                    cache_path,
                )

        samples = [
            sample_from_dict(
                item,
                dtype=dtype,
                max_cycle_length=max_cycle_length,
                precompute_cycles=precompute_cycles,
            )
            for item in graph_list
        ]
        logger.info(
            "[Dataset] Loaded %d supervised graph(s) from '%s' (max_cycle_length=%s, precompute=%s)",
            len(samples),
            load_path,
            max_cycle_length,
            precompute_cycles,
        )
        return cls(samples, max_cycle_length=max_cycle_length)


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for Section 3.1 Multicut Neural Network training (pgs 8-10, App. E/H).

    Defaults match the paper's ``GCN_W_BN`` architecture and Adam optimization
    settings (lr=0.001, weight_decay=5e-4, betas=(0.9, 0.999), batch_size=200).
    Use :func:`make_irismp_training_config` or :func:`make_randommp_training_config`
    for dataset-specific paper presets.
    """

    # Model architecture (Section 3.1, 4.1, Appendix E/H)
    hidden_dim: int = DEFAULT_HIDDEN_DIM
    num_layers: int = DEFAULT_IRIS_DEPTH
    mlp_hidden_dims: tuple[int, ...] = DEFAULT_MLP_HIDDEN_DIMS
    use_edge_weights: bool = True
    use_signed_norm: bool = True
    use_batch_norm: bool = True  # pg 9: "For best results, we train all models using batch normalization."
    cut_threshold: float = DEFAULT_CUT_THRESHOLD

    # Loss & CCL schedule (pgs 8-9 Formula 9, Appendix H pg 31)
    alpha: float = DEFAULT_IRIS_ALPHA
    max_cycle_length: int = DEFAULT_IRIS_MAX_CYCLE_LENGTH
    only_cut_edges: bool = True  # pg 9: only consider a cycle if e is cut (y_hat_e >= 0.5)
    ccl_start_instances: int = 0
    ccl_ramp_instances: int = 0

    # Optimization (Appendix E & H, pgs 24 & 31)
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    adam_betas: tuple[float, float] = DEFAULT_ADAM_BETAS
    grad_clip_norm: float | None = None

    # Training horizon (set total_instances for paper's "M graphs" schedule, or num_epochs)
    num_epochs: int = 10
    total_instances: int | None = None
    eval_every_instances: int | None = None
    eval_batch_size: int | None = None
    eval_compute_raw_ccl: bool = True

    # Runtime & checkpointing
    seed: int = 0
    device: str = "auto"
    shuffle: bool = True
    checkpoint_dir: Path | None = None
    log_every_steps: int = 10

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}")
        if self.num_epochs <= 0 and self.total_instances is None:
            raise ValueError("Either num_epochs > 0 or total_instances must be set.")
        if self.total_instances is not None and self.total_instances <= 0:
            raise ValueError(
                f"total_instances must be positive when set, got {self.total_instances}"
            )

    def make_alpha_schedule(self) -> AlphaSchedule:
        return AlphaSchedule(
            target_alpha=self.alpha,
            start_instances=self.ccl_start_instances,
            ramp_instances=self.ccl_ramp_instances,
        )

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


def make_irismp_training_config(**overrides: Any) -> TrainingConfig:
    """Paper preset for IrisMP (Table 1 & Appendix E): depth=12, alpha=0.001, l=3."""

    defaults: dict[str, Any] = dict(
        hidden_dim=DEFAULT_HIDDEN_DIM,
        num_layers=DEFAULT_IRIS_DEPTH,
        mlp_hidden_dims=DEFAULT_MLP_HIDDEN_DIMS,
        use_batch_norm=True,
        alpha=DEFAULT_IRIS_ALPHA,
        max_cycle_length=DEFAULT_IRIS_MAX_CYCLE_LENGTH,
        only_cut_edges=True,
        ccl_start_instances=0,
        ccl_ramp_instances=0,
        batch_size=DEFAULT_BATCH_SIZE,
        learning_rate=DEFAULT_LEARNING_RATE,
        weight_decay=DEFAULT_WEIGHT_DECAY,
        adam_betas=DEFAULT_ADAM_BETAS,
    )
    defaults.update(overrides)
    return TrainingConfig(**defaults)


def make_randommp_training_config(**overrides: Any) -> TrainingConfig:
    """Paper preset for RandomMP (Table 1 & Appendix H): depth=20, alpha=0.01, l=8.

    Matches Appendix H (pg 31): 3.15M total instances with pure BCE for the first
    3M instances, linear alpha ramp to 0.01 over 100k instances, and 50k instances
    at alpha = 0.01.
    """

    defaults: dict[str, Any] = dict(
        hidden_dim=DEFAULT_HIDDEN_DIM,
        num_layers=DEFAULT_RANDOM_DEPTH,
        mlp_hidden_dims=DEFAULT_MLP_HIDDEN_DIMS,
        use_batch_norm=True,
        alpha=DEFAULT_RANDOM_ALPHA,
        max_cycle_length=DEFAULT_RANDOM_MAX_CYCLE_LENGTH,
        only_cut_edges=True,
        ccl_start_instances=DEFAULT_RANDOM_CCL_START_INSTANCES,
        ccl_ramp_instances=DEFAULT_RANDOM_CCL_RAMP_INSTANCES,
        total_instances=DEFAULT_RANDOM_TOTAL_INSTANCES,
        eval_every_instances=20_000,
        batch_size=DEFAULT_BATCH_SIZE,
        learning_rate=DEFAULT_LEARNING_RATE,
        weight_decay=DEFAULT_WEIGHT_DECAY,
        adam_betas=DEFAULT_ADAM_BETAS,
    )
    defaults.update(overrides)
    return TrainingConfig(**defaults)


@dataclass(frozen=True)
class TrainingStepMetrics:
    """Per-step optimization diagnostics logged during supervised training."""

    step: int
    epoch: int
    instances_seen: int
    batch_graphs: int
    batch_edges: int
    loss: float
    bce_loss: float
    ccl_loss: float
    raw_ccl: float
    alpha: float
    active_cycle_terms: int
    edge_accuracy: float
    step_time_s: float


@dataclass(frozen=True)
class EvaluationMetrics:
    """Validation/test evaluation metrics including rounding & optimal objective ratio.

    Matches the metrics reported in Section 4.1, Fig. 5, Fig. 6, and Fig. 17:
        - ``bce_loss``: mean BCE loss over all edges (Figs. 5b, 17a)
        - ``ccl_loss``: alpha-scaled mean CCL per graph
        - ``raw_ccl``: unscaled mean CCL per graph (Fig. 17b)
        - ``raw_feasibility_ratio``: fraction of graphs feasible BEFORE rounding (Fig. 6a)
        - ``optimal_solution_ratio``: fraction of graphs achieving optimal cost after rounding (Fig. 6b)
        - ``optimal_objective_ratio``: mean ``m = max(0, w(y) / w(y_tilde))`` after rounding (pg 10, Figs. 6c, 17c)
    """

    instances_seen: int
    num_graphs: int
    num_edges: int
    loss: float
    bce_loss: float
    ccl_loss: float
    raw_ccl: float
    alpha: float
    raw_edge_accuracy: float
    feasible_edge_accuracy: float
    raw_feasibility_ratio: float
    optimal_solution_ratio: float
    optimal_objective_ratio: float
    mean_reinstated_edges: float
    eval_time_s: float


@dataclass
class TrainingHistory:
    """Recorded training and validation curves across a full training run."""

    train_steps: list[TrainingStepMetrics] = field(default_factory=list)
    validations: list[EvaluationMetrics] = field(default_factory=list)
    best_optimal_objective_ratio: float = -1.0
    best_checkpoint_path: Path | None = None


@torch.no_grad()
def evaluate_model(
    model: MulticutNeuralNetwork,
    dataset: MulticutDataset,
    criterion: MulticutLoss,
    device: torch.device | str,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    alpha: float | None = None,
    compute_raw_ccl: bool = True,
    instances_seen: int = 0,
    opt_tol: float = 1e-6,
) -> EvaluationMetrics:
    """Evaluate ``model`` with rounding ``f_r`` enabled on ``dataset`` (pgs 8-10).

    Computes edge-level BCE/accuracy, graph-level CCL/raw CCL, pre-rounding
    feasibility ratio (Fig. 6a), exact optimal solution ratio (Fig. 6b), and
    mean optimal objective ratio ``m = max(0, w(y) / w(y_tilde))`` (pg 10).
    """

    if len(dataset) == 0:
        raise ValueError("Cannot evaluate on an empty dataset.")

    t_start = time.perf_counter()
    dev = torch.device(device)
    was_training = model.training
    model.eval()

    eff_alpha = criterion.alpha if alpha is None else float(alpha)
    need_cycles = compute_raw_ccl or (eff_alpha > 0.0)

    total_graphs = 0
    total_edges = 0
    weighted_bce = 0.0
    weighted_ccl = 0.0
    weighted_raw_ccl = 0.0
    correct_raw_edges = 0
    correct_feasible_edges = 0
    feasible_raw_graphs = 0
    optimal_graphs = 0
    sum_opt_obj_ratio = 0.0
    total_reinstated = 0

    try:
        for start in range(0, len(dataset), batch_size):
            chunk = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            batch = collate_training_samples(
                chunk,
                include_cycles=need_cycles,
                max_cycle_length=criterion.max_cycle_length if need_cycles else None,
            ).to(dev)

            output = model.forward_graph(batch.graph, round_solution=True)
            assert output.rounding is not None
            assert batch.graph.undirected_edge_weights is not None

            breakdown = criterion(
                output.probabilities,
                batch.edge_labels,
                cycles_by_length=batch.chordless_cycles,
                num_graphs=batch.num_graphs,
                alpha=eff_alpha,
                compute_raw_ccl_when_zero=compute_raw_ccl,
            )

            num_e = int(batch.edge_labels.shape[0])
            num_g = batch.num_graphs
            total_graphs += num_g
            total_edges += num_e
            weighted_bce += float(breakdown.bce_loss.item()) * num_e
            weighted_ccl += float(breakdown.ccl_loss.item()) * num_g
            weighted_raw_ccl += float(breakdown.raw_ccl) * num_g

            targets_long = (batch.edge_labels >= 0.5).to(torch.long)
            raw_labels = output.rounding.raw_labels
            feasible_labels = output.rounding.feasible_labels
            reinstated_mask = output.rounding.reinstated_mask

            correct_raw_edges += int((raw_labels == targets_long).sum().item())
            correct_feasible_edges += int((feasible_labels == targets_long).sum().item())
            total_reinstated += output.rounding.num_reinstated

            # Per-graph feasibility before rounding, objective cost, and optimality ratio.
            weights_cpu = batch.graph.undirected_edge_weights.detach().cpu().numpy().astype(np.float64)
            feasible_cpu = feasible_labels.detach().cpu().numpy()
            reinstated_cpu = reinstated_mask.detach().cpu().numpy()

            edge_offset = 0
            for e_count, opt_cost in zip(batch.edge_counts, batch.optimal_costs):
                end = edge_offset + e_count
                g_reinstated = int(reinstated_cpu[edge_offset:end].sum())
                if g_reinstated == 0:
                    feasible_raw_graphs += 1

                g_cost = float(np.dot(weights_cpu[edge_offset:end], feasible_cpu[edge_offset:end]))
                if g_cost <= opt_cost + opt_tol:
                    optimal_graphs += 1
                sum_opt_obj_ratio += compute_optimal_objective_ratio(g_cost, opt_cost)
                edge_offset = end
    finally:
        model.train(was_training)

    mean_bce = weighted_bce / max(1, total_edges)
    mean_ccl = weighted_ccl / max(1, total_graphs)
    mean_raw_ccl = weighted_raw_ccl / max(1, total_graphs)
    metrics = EvaluationMetrics(
        instances_seen=instances_seen,
        num_graphs=total_graphs,
        num_edges=total_edges,
        loss=mean_bce + mean_ccl,
        bce_loss=mean_bce,
        ccl_loss=mean_ccl,
        raw_ccl=mean_raw_ccl,
        alpha=eff_alpha,
        raw_edge_accuracy=correct_raw_edges / max(1, total_edges),
        feasible_edge_accuracy=correct_feasible_edges / max(1, total_edges),
        raw_feasibility_ratio=feasible_raw_graphs / max(1, total_graphs),
        optimal_solution_ratio=optimal_graphs / max(1, total_graphs),
        optimal_objective_ratio=sum_opt_obj_ratio / max(1, total_graphs),
        mean_reinstated_edges=total_reinstated / max(1, total_graphs),
        eval_time_s=time.perf_counter() - t_start,
    )

    logger.info(
        "[Validation @ %d graphs] L=%.5f (BCE=%.5f, CCL=%.5f, raw_ccl=%.4f, alpha=%.5f) | "
        "opt_obj_ratio=%.4f | feasibility=%.4f | opt_sol=%.4f | "
        "acc(raw=%.4f, feas=%.4f) | reinstated/graph=%.2f | time=%.2fs",
        metrics.instances_seen,
        metrics.loss,
        metrics.bce_loss,
        metrics.ccl_loss,
        metrics.raw_ccl,
        metrics.alpha,
        metrics.optimal_objective_ratio,
        metrics.raw_feasibility_ratio,
        metrics.optimal_solution_ratio,
        metrics.raw_edge_accuracy,
        metrics.feasible_edge_accuracy,
        metrics.mean_reinstated_edges,
        metrics.eval_time_s,
    )
    return metrics


class MulticutTrainer:
    """Supervised trainer for :class:`MulticutNeuralNetwork` (Section 3.1, pgs 8-10).

    Manages the training loop with:
        - ``MulticutNeuralNetwork`` (``GCN_W_BN`` + bidirectional MLP edge classifier)
        - ``Adam`` optimizer (default: lr=0.001, weight_decay=5e-4, betas=(0.9, 0.999))
        - ``MulticutLoss`` (``L = L_BCE + L_CCL``, Formula 9)
        - ``AlphaSchedule`` (optional BCE warmup -> linear ramp -> constant alpha)
        - Validation with connected-component rounding ``f_r`` and best-model
          checkpointing by optimal objective ratio after rounding.
    """

    def __init__(
        self,
        config: TrainingConfig,
        *,
        model: MulticutNeuralNetwork | None = None,
    ) -> None:
        self.config = config
        self.device = config.resolve_device()

        torch.manual_seed(config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)

        if model is None:
            self.model = MulticutNeuralNetwork(
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                mlp_hidden_dims=config.mlp_hidden_dims,
                use_edge_weights=config.use_edge_weights,
                use_signed_norm=config.use_signed_norm,
                use_batch_norm=config.use_batch_norm,
                cut_threshold=config.cut_threshold,
            )
        else:
            self.model = model
        self.model.to(self.device)

        self.alpha_schedule = config.make_alpha_schedule()
        self.criterion = MulticutLoss(
            alpha=config.alpha,
            max_cycle_length=config.max_cycle_length,
            only_cut_edges=config.only_cut_edges,
            cut_threshold=config.cut_threshold,
        )
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=config.adam_betas,
        )

        self.global_step: int = 0
        self.instances_seen: int = 0
        self.current_epoch: int = 0
        self.history = TrainingHistory()

        num_params = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "[Trainer] Initialized MulticutNeuralNetwork (params=%d, depth=%d, "
            "hidden_dim=%d, bn=%s, device=%s) | Adam(lr=%g, wd=%g, betas=%s) | "
            "CCL(alpha=%g, l=%d, only_cut=%s, start=%d, ramp=%d)",
            num_params,
            self.model.node_encoder.num_layers,
            self.model.node_encoder.hidden_dim,
            self.model.node_encoder.use_batch_norm,
            self.device,
            config.learning_rate,
            config.weight_decay,
            config.adam_betas,
            config.alpha,
            config.max_cycle_length,
            config.only_cut_edges,
            config.ccl_start_instances,
            config.ccl_ramp_instances,
        )

    def current_alpha(self, next_batch_size: int = 0) -> float:
        """Return scheduled ``alpha`` for the upcoming batch."""

        return self.alpha_schedule.value_at(self.instances_seen + next_batch_size)

    def train_step(self, batch: TrainingBatch) -> TrainingStepMetrics:
        """Execute one forward, loss (``L_BCE + L_CCL``), backward, and Adam update step."""

        t0 = time.perf_counter()
        self.model.train()
        batch_dev = batch.to(self.device)

        next_instances = self.instances_seen + batch_dev.num_graphs
        alpha = self.alpha_schedule.value_at(next_instances)

        self.optimizer.zero_grad(set_to_none=True)
        # During training, skip non-differentiable rounding f_r and supervise y_hat directly.
        output = self.model.forward_graph(batch_dev.graph, round_solution=False)

        breakdown = self.criterion(
            output.probabilities,
            batch_dev.edge_labels,
            cycles_by_length=batch_dev.chordless_cycles,
            num_nodes=batch_dev.graph.num_nodes,
            undirected_edges=batch_dev.graph.undirected_edges,
            num_graphs=batch_dev.num_graphs,
            alpha=alpha,
            compute_raw_ccl_when_zero=False,
        )
        breakdown.total_loss.backward()

        if self.config.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.config.grad_clip_norm
            )

        self.optimizer.step()

        self.global_step += 1
        self.instances_seen = next_instances

        with torch.no_grad():
            preds = (output.probabilities >= self.config.cut_threshold).to(torch.long)
            targets = (batch_dev.edge_labels >= 0.5).to(torch.long)
            edge_acc = float((preds == targets).float().mean().item()) if preds.numel() > 0 else 1.0

        metrics = TrainingStepMetrics(
            step=self.global_step,
            epoch=self.current_epoch,
            instances_seen=self.instances_seen,
            batch_graphs=batch_dev.num_graphs,
            batch_edges=int(batch_dev.edge_labels.shape[0]),
            loss=float(breakdown.total_loss.detach().item()),
            bce_loss=float(breakdown.bce_loss.detach().item()),
            ccl_loss=float(breakdown.ccl_loss.detach().item()),
            raw_ccl=float(breakdown.raw_ccl),
            alpha=float(breakdown.alpha),
            active_cycle_terms=breakdown.active_cycle_terms,
            edge_accuracy=edge_acc,
            step_time_s=time.perf_counter() - t0,
        )
        self.history.train_steps.append(metrics)

        if self.config.log_every_steps > 0 and (
            self.global_step == 1 or self.global_step % self.config.log_every_steps == 0
        ):
            logger.info(
                "[Train step=%d | epoch=%d | graphs=%d] L=%.5f (BCE=%.5f, CCL=%.5f, "
                "raw_ccl=%.4f, alpha=%.5f) | edge_acc=%.4f | time=%.3fs",
                metrics.step,
                metrics.epoch,
                metrics.instances_seen,
                metrics.loss,
                metrics.bce_loss,
                metrics.ccl_loss,
                metrics.raw_ccl,
                metrics.alpha,
                metrics.edge_accuracy,
                metrics.step_time_s,
            )

        return metrics

    def evaluate(
        self,
        dataset: MulticutDataset,
        *,
        alpha: float | None = None,
        compute_raw_ccl: bool | None = None,
    ) -> EvaluationMetrics:
        """Evaluate the current model on ``dataset`` with rounding enabled."""

        eval_bs = (
            self.config.eval_batch_size
            if self.config.eval_batch_size is not None
            else self.config.batch_size
        )
        eval_alpha = self.alpha_schedule.value_at(self.instances_seen) if alpha is None else alpha
        eval_raw = (
            self.config.eval_compute_raw_ccl
            if compute_raw_ccl is None
            else compute_raw_ccl
        )
        return evaluate_model(
            self.model,
            dataset,
            self.criterion,
            self.device,
            batch_size=eval_bs,
            alpha=eval_alpha,
            compute_raw_ccl=eval_raw,
            instances_seen=self.instances_seen,
        )

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        val_metrics: EvaluationMetrics | None = None,
    ) -> Path:
        """Persist model weights, optimizer state, config, and training progress."""

        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(self.config)
        if cfg_dict.get("checkpoint_dir") is not None:
            cfg_dict["checkpoint_dir"] = str(cfg_dict["checkpoint_dir"])

        payload: dict[str, Any] = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "instances_seen": self.instances_seen,
            "current_epoch": self.current_epoch,
            "best_optimal_objective_ratio": self.history.best_optimal_objective_ratio,
            "config": cfg_dict,
            "val_metrics": asdict(val_metrics) if val_metrics is not None else None,
        }
        torch.save(payload, ckpt_path)
        logger.debug("[Checkpoint] Saved training checkpoint to '%s'", ckpt_path)
        return ckpt_path

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        load_optimizer: bool = True,
    ) -> dict[str, Any]:
        """Restore model (and optionally optimizer and step counters) from checkpoint."""

        ckpt_path = Path(path)
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"])
        if load_optimizer and "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.global_step = int(payload.get("global_step", 0))
        self.instances_seen = int(payload.get("instances_seen", 0))
        self.current_epoch = int(payload.get("current_epoch", 0))
        self.history.best_optimal_objective_ratio = float(
            payload.get("best_optimal_objective_ratio", -1.0)
        )
        logger.info(
            "[Checkpoint] Loaded '%s' (step=%d, epoch=%d, instances_seen=%d, best_opt_ratio=%.4f)",
            ckpt_path,
            self.global_step,
            self.current_epoch,
            self.instances_seen,
            self.history.best_optimal_objective_ratio,
        )
        return payload

    def _run_validation_and_checkpoint(
        self,
        val_dataset: MulticutDataset,
    ) -> EvaluationMetrics:
        """Run validation, record metrics, and update best/last checkpoints."""

        metrics = self.evaluate(val_dataset)
        self.history.validations.append(metrics)

        is_new_best = metrics.optimal_objective_ratio > self.history.best_optimal_objective_ratio
        if is_new_best:
            self.history.best_optimal_objective_ratio = metrics.optimal_objective_ratio

        if self.config.checkpoint_dir is not None:
            ckpt_dir = Path(self.config.checkpoint_dir)
            self.save_checkpoint(ckpt_dir / "last_checkpoint.pt", val_metrics=metrics)
            if is_new_best:
                best_path = self.save_checkpoint(
                    ckpt_dir / "best_model.pt", val_metrics=metrics
                )
                self.history.best_checkpoint_path = best_path
                logger.info(
                    "[Checkpoint] New best model (opt_obj_ratio=%.4f) saved to '%s'",
                    metrics.optimal_objective_ratio,
                    best_path,
                )
        return metrics

    def fit(
        self,
        train_dataset: MulticutDataset,
        val_dataset: MulticutDataset | None = None,
    ) -> TrainingHistory:
        """Train ``self.model`` for ``config.total_instances`` or ``config.num_epochs``."""

        if len(train_dataset) == 0:
            raise ValueError("Cannot train on an empty train_dataset.")

        rng = np.random.default_rng(self.config.seed)
        target_instances = self.config.total_instances
        max_epochs = self.config.num_epochs if target_instances is None else 10**9
        next_eval_at = (
            self.instances_seen + self.config.eval_every_instances
            if self.config.eval_every_instances is not None
            else None
        )
        last_validated_instances = -1

        for _ in range(max_epochs):
            if target_instances is not None and self.instances_seen >= target_instances:
                break
            self.current_epoch += 1

            indices = np.arange(len(train_dataset), dtype=np.int64)
            if self.config.shuffle:
                rng.shuffle(indices)

            for start in range(0, len(indices), self.config.batch_size):
                if target_instances is not None and self.instances_seen >= target_instances:
                    break
                end = min(start + self.config.batch_size, len(indices))
                if target_instances is not None:
                    remaining = target_instances - self.instances_seen
                    end = min(end, start + remaining)

                chunk = [train_dataset[int(i)] for i in indices[start:end]]
                upcoming_alpha = self.alpha_schedule.value_at(
                    self.instances_seen + len(chunk)
                )
                need_cycles = upcoming_alpha > 0.0
                batch = collate_training_samples(
                    chunk,
                    include_cycles=need_cycles,
                    max_cycle_length=self.config.max_cycle_length if need_cycles else None,
                )
                self.train_step(batch)

                if (
                    val_dataset is not None
                    and next_eval_at is not None
                    and self.instances_seen >= next_eval_at
                ):
                    self._run_validation_and_checkpoint(val_dataset)
                    last_validated_instances = self.instances_seen
                    while next_eval_at <= self.instances_seen:
                        next_eval_at += self.config.eval_every_instances  # type: ignore[operator]

            # End-of-epoch validation when not using strictly instance-periodic validation.
            if (
                val_dataset is not None
                and self.config.eval_every_instances is None
                and last_validated_instances != self.instances_seen
            ):
                self._run_validation_and_checkpoint(val_dataset)
                last_validated_instances = self.instances_seen

        # Final validation & checkpoint if not already evaluated at the exact final step.
        if val_dataset is not None and last_validated_instances != self.instances_seen:
            self._run_validation_and_checkpoint(val_dataset)
        elif val_dataset is None and self.config.checkpoint_dir is not None:
            self.save_checkpoint(Path(self.config.checkpoint_dir) / "last_checkpoint.pt")

        return self.history


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the Section 3.1 Multicut Neural Network (GCN_W_BN + MLP) with "
            "L = L_BCE + L_CCL (Formula 9) on IrisMP or RandomMP."
        )
    )
    parser.add_argument(
        "--preset",
        choices=("irismp", "randommp"),
        default="irismp",
        help="Dataset/model hyperparameter preset from Table 1 & Appendix E/H.",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=None,
        help="Training .npz path (defaults to dataset/<preset>_train.npz).",
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=None,
        help="Validation .npz path (defaults to dataset/<preset>_validation.npz).",
    )
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--no-batch-norm", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--max-cycle-length", type=int, default=None)
    parser.add_argument("--ccl-start-instances", type=int, default=None)
    parser.add_argument("--ccl-ramp-instances", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--total-instances", type=int, default=None)
    parser.add_argument("--eval-every-instances", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--precompute-cycles",
        action="store_true",
        help="Precompute chordless cycles cc(G, l) for all graphs before training.",
    )
    parser.add_argument(
        "--no-solve-missing-ilp",
        action="store_true",
        help="Fail instead of solving missing ground-truth y_tilde with ILP on load.",
    )
    parser.add_argument(
        "--cache-train-annotated",
        type=Path,
        default=None,
        help="Optional .npz cache path to persist ILP-solved training graphs.",
    )
    parser.add_argument(
        "--cache-val-annotated",
        type=Path,
        default=None,
        help="Optional .npz cache path to persist ILP-solved validation graphs.",
    )
    parser.add_argument("--ilp-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every-steps", type=int, default=10)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING"),
        default="INFO",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="[%(levelname)s] %(name)s: %(message)s",
    )

    overrides: dict[str, Any] = {
        "seed": args.seed,
        "device": args.device,
        "log_every_steps": args.log_every_steps,
        "checkpoint_dir": args.checkpoint_dir,
    }
    if args.hidden_dim is not None:
        overrides["hidden_dim"] = args.hidden_dim
    if args.num_layers is not None:
        overrides["num_layers"] = args.num_layers
    if args.no_batch_norm:
        overrides["use_batch_norm"] = False
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["learning_rate"] = args.lr
    if args.weight_decay is not None:
        overrides["weight_decay"] = args.weight_decay
    if args.alpha is not None:
        overrides["alpha"] = args.alpha
    if args.max_cycle_length is not None:
        overrides["max_cycle_length"] = args.max_cycle_length
    if args.ccl_start_instances is not None:
        overrides["ccl_start_instances"] = args.ccl_start_instances
    if args.ccl_ramp_instances is not None:
        overrides["ccl_ramp_instances"] = args.ccl_ramp_instances
    if args.epochs is not None:
        overrides["num_epochs"] = args.epochs
        if args.total_instances is None:
            overrides["total_instances"] = None
    if args.total_instances is not None:
        overrides["total_instances"] = args.total_instances
    if args.eval_every_instances is not None:
        overrides["eval_every_instances"] = args.eval_every_instances

    config = (
        make_irismp_training_config(**overrides)
        if args.preset == "irismp"
        else make_randommp_training_config(**overrides)
    )

    train_path = args.train_path or Path(f"dataset/{args.preset}_train.npz")
    val_path = args.val_path or Path(f"dataset/{args.preset}_validation.npz")

    train_dataset = MulticutDataset.from_npz(
        train_path,
        limit=args.limit_train,
        max_cycle_length=config.max_cycle_length,
        precompute_cycles=args.precompute_cycles,
        solve_missing_ilp=not args.no_solve_missing_ilp,
        ilp_workers=args.ilp_workers,
        cache_annotated_path=args.cache_train_annotated,
    )
    val_dataset: MulticutDataset | None = None
    if val_path.exists():
        val_dataset = MulticutDataset.from_npz(
            val_path,
            limit=args.limit_val,
            max_cycle_length=config.max_cycle_length,
            precompute_cycles=args.precompute_cycles,
            solve_missing_ilp=not args.no_solve_missing_ilp,
            ilp_workers=args.ilp_workers,
            cache_annotated_path=args.cache_val_annotated,
        )

    trainer = MulticutTrainer(config)
    if args.resume is not None:
        trainer.load_checkpoint(args.resume)

    history = trainer.fit(train_dataset, val_dataset)
    if history.validations:
        last_val = history.validations[-1]
        logger.info(
            "Training finished after %d instances (%d steps). "
            "Final val opt_obj_ratio=%.4f (best=%.4f), feasibility=%.4f, BCE=%.5f.",
            trainer.instances_seen,
            trainer.global_step,
            last_val.optimal_objective_ratio,
            max(history.best_optimal_objective_ratio, last_val.optimal_objective_ratio),
            last_val.raw_feasibility_ratio,
            last_val.bce_loss,
        )
    else:
        logger.info(
            "Training finished after %d instances (%d steps).",
            trainer.instances_seen,
            trainer.global_step,
        )
