"""Section 3.1 Multicut Neural Network: Node-to-Edge Mapping, Edge Classifier, and Rounding.

Completes Section 3.1 (page 8, before the Training section) of Jung & Keuper (2022):
    "Learning to solve Minimum Cost Multicuts efficiently using Edge-Weighted
    Graph Convolutional Neural Networks" (arXiv:2204.01366v1).

Implements the full three-stage architecture ``y_{u,v} = f_r(f_c(f_e(G, w)))``:
    1. **Edge Representation Mapping (``f_e``)**:
       - Node encoder :class:`edge_representation_gcn.EdgeRepresentationGCN`
         (Formulas 5-8) mapping ``(G, w)`` to node embeddings ``h_u in R^F``.
       - **Node-to-Edge Representation Mapping** (:class:`NodeToEdgeMapping`):
         concatenates endpoint embeddings in both directions
         ``h_{u,v} = [h_u; h_v] in R^(2F)`` and ``h_{v,u} = [h_v; h_u] in R^(2F)``
         to resolve undirected edge order ambiguity.
    2. **Edge Classification (``f_c``)** (:class:`EdgeClassifierMLP`):
       - MLP (default: 2 hidden layers of 256 neurons with BatchNorm1d + ReLU,
         per Appendix E/H) classifying all ``2|E|`` directional representations
         into cut probabilities in ``[0, 1]``, then averaging both directions:
         ``y_hat_{u,v} = 0.5 * (p(h_{u,v}) + p(h_{v,u})) in [0, 1]``.
    3. **Feasibility Rounding (``f_r``)** (:class:`ConnectedComponentLabeling`,
       :class:`ConnectedComponentRounding`):
       - Thresholds ``y_hat`` at ``0.5`` to obtain raw binary edge cuts
         ``y_raw in {0, 1}^|E|``.
       - Computes connected component labeling on the uncut subgraph using an
         iterative GPU/CPU-compatible message-passing layer.
       - Reinstates removed edges whose endpoints remain in the same connected
         component, guaranteeing feasibility w.r.t. the cycle inequalities Eq. (2).

Set logging level to ``logging.DEBUG`` to inspect detailed tensor statistics,
directional symmetry discrepancies, message-passing CCL convergence, reinstated
edge counts, and raw vs. rounded multicut objective values.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn

from edge_representation_gcn import (
    ActivationName,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_IRIS_DEPTH,
    EdgeRepresentationGCN,
    MulticutGraph,
    _build_fig2_example_graph,
    _make_activation,
    _tensor_stats,
    batch_multicut_graphs,
    load_multicut_graphs_from_npz,
)


logger = logging.getLogger(__name__)

DEFAULT_MLP_HIDDEN_DIMS: tuple[int, ...] = (256, 256)
DEFAULT_CUT_THRESHOLD: float = 0.5


@dataclass(frozen=True)
class RoundingResult:
    """Output of thresholding and message-passing connected component rounding (``f_r``).

    Attributes:
        raw_labels: Raw thresholded binary edge cuts ``y_raw in {0, 1}^|E|`` (``1`` = cut).
        feasible_labels: Postprocessed feasible multicut labels ``y in {0, 1}^|E|``
            satisfying all cycle inequalities Eq. (2).
        component_ids: Connected-component (cluster) ID per node, shape ``(|V|,)``.
        reinstated_mask: Boolean mask of shape ``(|E|,)`` marking edges that were cut in
            ``raw_labels`` (``1``) but reinstated to uncut (``0``) because both endpoints
            remained in the same connected component.
        num_reinstated: Count of reinstated (cycle-violating) cut edges.
        num_components: Number of connected components in the uncut graph.
        ccl_iterations: Number of message-passing iterations taken to reach convergence.
    """

    raw_labels: Tensor
    feasible_labels: Tensor
    component_ids: Tensor
    reinstated_mask: Tensor
    num_reinstated: int
    num_components: int
    ccl_iterations: int


@dataclass(frozen=True)
class MulticutOutput:
    """Structured output of :class:`MulticutNeuralNetwork` (``y = f_r(f_c(f_e(G, w)))``).

    Attributes:
        probabilities: Differentiable edge cut likelihoods ``y_hat in [0, 1]^|E|``.
        node_embeddings: Learned node embeddings ``h^(T) in R^(|V| x F)``.
        rounding: Present when ``round_solution=True``; ``None`` otherwise.
    """

    probabilities: Tensor
    node_embeddings: Tensor
    rounding: RoundingResult | None = None

    @property
    def raw_labels(self) -> Tensor | None:
        return self.rounding.raw_labels if self.rounding is not None else None

    @property
    def feasible_labels(self) -> Tensor | None:
        return self.rounding.feasible_labels if self.rounding is not None else None

    @property
    def component_ids(self) -> Tensor | None:
        return self.rounding.component_ids if self.rounding is not None else None


def _validate_undirected_edges(num_nodes: int, undirected_edges: Tensor) -> Tensor:
    """Validate undirected edge tensor of shape ``(E, 2)``."""

    if undirected_edges.ndim != 2 or undirected_edges.shape[1] != 2:
        raise ValueError(
            f"undirected_edges must have shape (E, 2), got {tuple(undirected_edges.shape)}"
        )
    if undirected_edges.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            f"undirected_edges must be an integer tensor, got {undirected_edges.dtype}"
        )
    edges_long = undirected_edges.long()
    if edges_long.numel() > 0:
        min_idx = int(edges_long.min().item())
        max_idx = int(edges_long.max().item())
        if min_idx < 0 or max_idx >= num_nodes:
            raise ValueError(
                f"undirected_edges contains indices outside [0, {num_nodes - 1}]: "
                f"min={min_idx}, max={max_idx}"
            )
    return edges_long


def map_nodes_to_edges(
    node_embeddings: Tensor,
    undirected_edges: Tensor,
) -> Tensor:
    """Map node embeddings to bidirectional concatenated edge representations (pg 8).

    For each undirected edge ``(u, v)``, generates both directional concatenations:
        - ``h_{u,v} = [h_u; h_v] in R^(2F)`` (first ``|E|`` rows)
        - ``h_{v,u} = [h_v; h_u] in R^(2F)`` (last ``|E|`` rows)

    Doubling the edges allows the subsequent edge classifier to evaluate both
    orientations and average them for exact invariance to endpoint ordering.

    Args:
        node_embeddings: Node feature matrix ``H in R^(|V| x F)``.
        undirected_edges: Undirected edge list of shape ``(|E|, 2)``.

    Returns:
        Directional edge embeddings of shape ``(2|E|, 2F)``.
    """

    if node_embeddings.ndim != 2:
        raise ValueError(
            f"node_embeddings must have shape (N, F), got {tuple(node_embeddings.shape)}"
        )
    num_nodes, feat_dim = node_embeddings.shape
    edges_long = _validate_undirected_edges(num_nodes, undirected_edges)
    num_edges = edges_long.shape[0]

    if num_edges == 0:
        empty = node_embeddings.new_empty((0, 2 * feat_dim))
        logger.debug(
            "[Node-to-Edge] Empty edge list: node_embeddings=%s -> edge_embeddings=%s",
            tuple(node_embeddings.shape),
            tuple(empty.shape),
        )
        return empty

    u = edges_long[:, 0]
    v = edges_long[:, 1]
    h_u = node_embeddings[u]
    h_v = node_embeddings[v]

    h_uv = torch.cat([h_u, h_v], dim=-1)
    h_vu = torch.cat([h_v, h_u], dim=-1)
    edge_embeddings = torch.cat([h_uv, h_vu], dim=0)

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "[Node-to-Edge] Mapped %d undirected edge(s) -> %d directional representations: "
            "node_emb=%s -> edge_emb=[%s]",
            num_edges,
            edge_embeddings.shape[0],
            tuple(node_embeddings.shape),
            _tensor_stats(edge_embeddings),
        )

    return edge_embeddings


class NodeToEdgeMapping(nn.Module):
    """Module wrapper around :func:`map_nodes_to_edges` (Section 3.1, pg 8)."""

    def forward(self, node_embeddings: Tensor, undirected_edges: Tensor) -> Tensor:
        return map_nodes_to_edges(node_embeddings, undirected_edges)


class EdgeClassifierMLP(nn.Module):
    """Edge classification MLP ``f_c`` with bidirectional averaging (Section 3.1, pg 8).

    Architecture (Appendix E & H, pgs 24 & 31):
        - Input dimension: ``2 * node_dim`` (default ``256`` for ``F = 128``)
        - Hidden layers: 2 hidden layers of 256 neurons each (configurable via
          ``hidden_dims``), each followed by optional ``BatchNorm1d`` and activation
        - Output layer: 1 scalar logit per directional edge -> ``sigmoid``
        - Bidirectional averaging: ``y_hat_e = 0.5 * (p_{u,v} + p_{v,u}) in [0, 1]``

    Evaluating both ``[h_u; h_v]`` and ``[h_v; h_u]`` together in a single ``2|E|``
    batch guarantees exact invariance to swapping ``(u, v) <-> (v, u)`` even when
    ``BatchNorm1d`` is active during training.
    """

    def __init__(
        self,
        node_dim: int = DEFAULT_HIDDEN_DIM,
        hidden_dims: Sequence[int] = DEFAULT_MLP_HIDDEN_DIMS,
        *,
        use_batch_norm: bool = True,
        activation: ActivationName = "relu",
        bias: bool = True,
    ) -> None:
        super().__init__()
        if node_dim <= 0:
            raise ValueError(f"node_dim must be positive, got {node_dim}")
        if any(dim <= 0 for dim in hidden_dims):
            raise ValueError(f"All hidden_dims must be positive, got {tuple(hidden_dims)}")

        self.node_dim = node_dim
        self.in_dim = 2 * node_dim
        self.hidden_dims = tuple(hidden_dims)
        self.use_batch_norm = use_batch_norm
        self.activation_name: ActivationName = activation

        modules: list[nn.Module] = []
        prev_dim = self.in_dim
        for hidden_dim in self.hidden_dims:
            modules.append(nn.Linear(prev_dim, hidden_dim, bias=bias))
            if use_batch_norm:
                modules.append(nn.BatchNorm1d(hidden_dim))
            act = _make_activation(activation)
            if act is not None:
                modules.append(act)
            prev_dim = hidden_dim
        modules.append(nn.Linear(prev_dim, 1, bias=bias))
        self.mlp = nn.Sequential(*modules)

        logger.debug(
            "Initialized EdgeClassifierMLP: in_dim=%d, hidden_dims=%s, "
            "use_batch_norm=%s, activation=%s",
            self.in_dim,
            self.hidden_dims,
            self.use_batch_norm,
            self.activation_name,
        )

    def forward(
        self,
        directional_edge_embeddings: Tensor,
        *,
        return_directional: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """Classify bidirectional edge embeddings into cut likelihoods ``y_hat in [0, 1]^|E|``.

        Args:
            directional_edge_embeddings: Tensor of shape ``(2|E|, 2F)`` produced by
                :func:`map_nodes_to_edges`, where rows ``[:E]`` correspond to ``(u, v)``
                and rows ``[E:]`` correspond to ``(v, u)``.
            return_directional: If ``True``, also return a dictionary containing
                ``logits_dir``, ``probs_uv``, and ``probs_vu``.

        Returns:
            Undirected edge cut likelihoods ``y_hat`` of shape ``(|E|,)``, or
            ``(y_hat, directional_dict)`` when ``return_directional=True``.
        """

        if (
            directional_edge_embeddings.ndim != 2
            or directional_edge_embeddings.shape[1] != self.in_dim
        ):
            raise ValueError(
                f"Expected directional_edge_embeddings of shape (2E, {self.in_dim}), "
                f"got {tuple(directional_edge_embeddings.shape)}"
            )
        num_dir = directional_edge_embeddings.shape[0]
        if num_dir % 2 != 0:
            raise ValueError(
                "directional_edge_embeddings must have an even number of rows (2|E|), "
                f"got {num_dir}"
            )
        num_edges = num_dir // 2

        if num_edges == 0:
            empty = directional_edge_embeddings.new_empty((0,))
            logger.debug("[Edge Classifier f_c] Empty edge batch -> returning shape=(0,)")
            if return_directional:
                return empty, {
                    "logits_dir": empty,
                    "probs_uv": empty,
                    "probs_vu": empty,
                }
            return empty

        logits_dir = self.mlp(directional_edge_embeddings).squeeze(-1)
        probs_dir = torch.sigmoid(logits_dir)
        probs_uv = probs_dir[:num_edges]
        probs_vu = probs_dir[num_edges:]
        y_hat = 0.5 * (probs_uv + probs_vu)

        if logger.isEnabledFor(logging.DEBUG):
            dir_diff = (probs_uv - probs_vu).detach().abs()
            mean_diff = float(dir_diff.mean().item())
            max_diff = float(dir_diff.max().item())
            cut_ratio = float((y_hat.detach() >= DEFAULT_CUT_THRESHOLD).float().mean().item())
            logger.debug(
                "[Edge Classifier f_c] |E|=%d (2|E|=%d) | logits_dir=[%s] | "
                "dir_asym(mean=%.4f, max=%.4f) | y_hat=[%s] | frac(>=0.5)=%.4f",
                num_edges,
                num_dir,
                _tensor_stats(logits_dir),
                mean_diff,
                max_diff,
                _tensor_stats(y_hat),
                cut_ratio,
            )

        if return_directional:
            return y_hat, {
                "logits_dir": logits_dir,
                "probs_uv": probs_uv,
                "probs_vu": probs_vu,
            }
        return y_hat


class ConnectedComponentLabeling(nn.Module):
    """Message-passing connected component labeling layer (Section 3.1, pg 8).

    Assigns each node the minimum node index in its connected component using
    iterative min-aggregation message passing:
        label_u^(k+1) = min(label_u^(k), min_{v in N_uncut(u)} label_v^(k))

    Implemented with PyTorch's ``scatter_reduce(..., reduce="amin")`` so the
    entire labeling executes natively on either CPU or GPU without host-device
    synchronization per edge.
    """

    def __init__(self, max_iters: int | None = None) -> None:
        super().__init__()
        if max_iters is not None and max_iters <= 0:
            raise ValueError(f"max_iters must be positive or None, got {max_iters}")
        self.max_iters = max_iters

    @torch.no_grad()
    def forward(
        self,
        num_nodes: int,
        kept_undirected_edges: Tensor,
    ) -> tuple[Tensor, int]:
        """Compute connected component IDs for all nodes on the uncut subgraph.

        Args:
            num_nodes: Total number of nodes ``|V|``.
            kept_undirected_edges: Uncut undirected edges of shape ``(|E_uncut|, 2)``.

        Returns:
            Tuple ``(component_ids, num_iterations)`` where ``component_ids`` has
            shape ``(num_nodes,)`` and dtype ``torch.long``.
        """

        if num_nodes < 0:
            raise ValueError(f"num_nodes must be non-negative, got {num_nodes}")
        edges_long = _validate_undirected_edges(num_nodes, kept_undirected_edges)
        device = edges_long.device

        labels = torch.arange(num_nodes, dtype=torch.long, device=device)
        if num_nodes <= 1 or edges_long.shape[0] == 0:
            logger.debug(
                "[CCL Message Passing] Trivial graph: |V|=%d, |E_uncut|=%d -> "
                "components=%d, iters=0",
                num_nodes,
                edges_long.shape[0],
                num_nodes,
            )
            return labels, 0

        u = edges_long[:, 0]
        v = edges_long[:, 1]
        src = torch.cat([u, v], dim=0)
        dst = torch.cat([v, u], dim=0)

        iter_limit = num_nodes if self.max_iters is None else self.max_iters
        iterations = 0
        converged = False

        for _ in range(iter_limit):
            iterations += 1
            neighbor_labels = labels[src]
            next_labels = labels.scatter_reduce(
                0,
                dst,
                neighbor_labels,
                reduce="amin",
                include_self=True,
            )
            if torch.equal(next_labels, labels):
                converged = True
                break
            labels = next_labels

        if not converged:
            logger.warning(
                "[CCL Message Passing] Reached max_iters=%d before full convergence "
                "(|V|=%d, |E_uncut|=%d).",
                iter_limit,
                num_nodes,
                edges_long.shape[0],
            )
        elif logger.isEnabledFor(logging.DEBUG):
            num_components = int(torch.unique(labels).numel())
            logger.debug(
                "[CCL Message Passing] Converged in %d iteration(s): |V|=%d, "
                "|E_uncut|=%d -> components=%d, device=%s",
                iterations,
                num_nodes,
                edges_long.shape[0],
                num_components,
                device,
            )

        return labels, iterations


class ConnectedComponentRounding(nn.Module):
    """Feasibility rounding function ``f_r`` via connected components (Section 3.1, pg 8).

    Steps:
        1. Threshold edge likelihoods ``y_hat in [0, 1]^|E|`` at ``threshold`` (0.5)
           to obtain raw binary cut labels ``y_raw in {0, 1}^|E|``.
        2. Remove cut edges (``y_raw == 1``) from ``E`` and run message-passing
           connected component labeling on the remaining uncut edges.
        3. Reinstate every cut edge whose endpoints remain in the same connected
           component: ``y_feasible[u, v] = 1[comp(u) != comp(v)]``.
    """

    def __init__(
        self,
        threshold: float = DEFAULT_CUT_THRESHOLD,
        *,
        max_ccl_iters: int | None = None,
    ) -> None:
        super().__init__()
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        self.threshold = threshold
        self.ccl = ConnectedComponentLabeling(max_iters=max_ccl_iters)

    @torch.no_grad()
    def forward(
        self,
        num_nodes: int,
        undirected_edges: Tensor,
        edge_probabilities: Tensor,
        *,
        edge_weights: Tensor | None = None,
    ) -> RoundingResult:
        """Round continuous cut probabilities into a feasible binary multicut solution.

        Args:
            num_nodes: Number of nodes ``|V|``.
            undirected_edges: Undirected edge list of shape ``(|E|, 2)``.
            edge_probabilities: Cut likelihoods ``y_hat in [0, 1]^|E|``.
            edge_weights: Optional undirected edge weights ``w`` of shape ``(|E|,)``
                used only for logging the multicut objective Eq. (1) when DEBUG is active.

        Returns:
            :class:`RoundingResult` containing ``raw_labels``, ``feasible_labels``,
            ``component_ids``, ``reinstated_mask``, and convergence statistics.
        """

        edges_long = _validate_undirected_edges(num_nodes, undirected_edges)
        if edge_probabilities.ndim != 1 or edge_probabilities.shape[0] != edges_long.shape[0]:
            raise ValueError(
                "edge_probabilities must have shape (|E|,) matching undirected_edges, "
                f"got {tuple(edge_probabilities.shape)} vs {edges_long.shape[0]}"
            )

        raw_labels = (edge_probabilities >= self.threshold).to(torch.long)
        keep_mask = raw_labels == 0
        kept_edges = edges_long[keep_mask]

        component_ids, ccl_iterations = self.ccl(num_nodes, kept_edges)

        if edges_long.shape[0] == 0:
            feasible_labels = raw_labels.clone()
            reinstated_mask = torch.zeros(0, dtype=torch.bool, device=edges_long.device)
        else:
            u = edges_long[:, 0]
            v = edges_long[:, 1]
            feasible_labels = (component_ids[u] != component_ids[v]).to(torch.long)
            reinstated_mask = (raw_labels == 1) & (feasible_labels == 0)

        num_reinstated = int(reinstated_mask.sum().item())
        num_components = int(torch.unique(component_ids).numel()) if num_nodes > 0 else 0

        if logger.isEnabledFor(logging.DEBUG):
            num_raw_cuts = int(raw_labels.sum().item())
            num_feasible_cuts = int(feasible_labels.sum().item())
            cost_info = ""
            if edge_weights is not None and edge_weights.shape[0] == edges_long.shape[0]:
                w = edge_weights.detach().to(device=raw_labels.device, dtype=torch.float64)
                raw_cost = float((w * raw_labels.double()).sum().item())
                feasible_cost = float((w * feasible_labels.double()).sum().item())
                cost_info = (
                    f" | objective c(y_raw)={raw_cost:.4f} -> "
                    f"c(y_feasible)={feasible_cost:.4f}"
                )
            logger.debug(
                "[Rounding f_r] threshold=%.2f | |E|=%d | raw_cuts=%d, "
                "feasible_cuts=%d, reinstated=%d (raw_feasible=%s) | "
                "components=%d (ccl_iters=%d)%s",
                self.threshold,
                edges_long.shape[0],
                num_raw_cuts,
                num_feasible_cuts,
                num_reinstated,
                num_reinstated == 0,
                num_components,
                ccl_iterations,
                cost_info,
            )

        return RoundingResult(
            raw_labels=raw_labels,
            feasible_labels=feasible_labels,
            component_ids=component_ids,
            reinstated_mask=reinstated_mask,
            num_reinstated=num_reinstated,
            num_components=num_components,
            ccl_iterations=ccl_iterations,
        )


class MulticutNeuralNetwork(nn.Module):
    """Complete Section 3.1 Multicut Neural Network: ``y_{u,v} = f_r(f_c(f_e(G, w)))``.

    Combines:
        1. :class:`EdgeRepresentationGCN` (Formulas 5-8) -> node embeddings ``H^(T)``
        2. :class:`NodeToEdgeMapping` -> bidirectional edge embeddings ``[h_u; h_v], [h_v; h_u]``
        3. :class:`EdgeClassifierMLP` (``f_c``) -> undirected cut likelihoods ``y_hat in [0, 1]^|E|``
        4. :class:`ConnectedComponentRounding` (``f_r``) -> feasible binary cut labels ``y in {0, 1}^|E|``
    """

    def __init__(
        self,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        num_layers: int = DEFAULT_IRIS_DEPTH,
        *,
        mlp_hidden_dims: Sequence[int] = DEFAULT_MLP_HIDDEN_DIMS,
        use_edge_weights: bool = True,
        use_signed_norm: bool = True,
        use_batch_norm: bool = True,
        gcn_activation: ActivationName = "relu",
        gcn_final_activation: bool = False,
        mlp_activation: ActivationName = "relu",
        cut_threshold: float = DEFAULT_CUT_THRESHOLD,
        max_ccl_iters: int | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.node_encoder = EdgeRepresentationGCN(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            use_edge_weights=use_edge_weights,
            use_signed_norm=use_signed_norm,
            use_batch_norm=use_batch_norm,
            activation=gcn_activation,
            final_activation=gcn_final_activation,
            bias=bias,
        )
        self.node_to_edge = NodeToEdgeMapping()
        self.edge_classifier = EdgeClassifierMLP(
            node_dim=hidden_dim,
            hidden_dims=mlp_hidden_dims,
            use_batch_norm=use_batch_norm,
            activation=mlp_activation,
            bias=bias,
        )
        self.rounder = ConnectedComponentRounding(
            threshold=cut_threshold,
            max_ccl_iters=max_ccl_iters,
        )

    def forward(
        self,
        num_nodes: int,
        edge_index: Tensor,
        edge_weights: Tensor,
        undirected_edges: Tensor,
        *,
        round_solution: bool | None = None,
        undirected_edge_weights: Tensor | None = None,
        initial_node_features: Tensor | None = None,
    ) -> MulticutOutput:
        """Run a single forward pass of the Multicut Neural Network.

        Args:
            num_nodes: Number of nodes ``|V|``.
            edge_index: Symmetric directed edges ``(2, 2|E|)`` for GCN message passing.
            edge_weights: Signed directed edge weights ``(2|E|,)``.
            undirected_edges: Undirected edges ``(|E|, 2)`` to classify and round.
            round_solution: Whether to execute ``f_r`` connected-component rounding.
                Defaults to ``not self.training`` (skipped during training unless requested,
                enabled automatically in ``eval()`` mode).
            undirected_edge_weights: Optional ``(|E|,)`` weights used for DEBUG logging of
                the multicut objective ``c(y)`` before and after rounding.
            initial_node_features: Optional custom ``h^(0)`` overriding Formula (8).

        Returns:
            :class:`MulticutOutput` with differentiable ``probabilities`` (``y_hat``),
            ``node_embeddings`` (``h^(T)``), and optional ``rounding`` result.
        """

        do_round = (not self.training) if round_solution is None else round_solution
        logger.debug(
            "Starting MulticutNeuralNetwork forward pass: |V|=%d, |E_undir|=%d, "
            "training=%s, round_solution=%s",
            num_nodes,
            undirected_edges.shape[0],
            self.training,
            do_round,
        )

        # f_e (part 1): Signed edge-weighted GCN node representations (Formulas 5-8)
        node_embeddings = self.node_encoder(
            num_nodes,
            edge_index,
            edge_weights,
            initial_node_features=initial_node_features,
        )

        # f_e (part 2) + f_c: Bidirectional Node-to-Edge concatenation & MLP edge
        # classification (pg 8). During large-graph eval inference (no grad), process
        # edges in chunks to keep peak RAM O(chunk * F) with bit-for-bit identical output.
        num_undir = int(undirected_edges.shape[0])
        edge_chunk = 250_000
        if not self.training and not torch.is_grad_enabled() and num_undir > edge_chunk:
            prob_chunks: list[Tensor] = []
            for start in range(0, num_undir, edge_chunk):
                dir_chunk = self.node_to_edge(
                    node_embeddings,
                    undirected_edges[start : start + edge_chunk],
                )
                prob_chunks.append(self.edge_classifier(dir_chunk))
            probabilities = torch.cat(prob_chunks, dim=0)
        else:
            directional_edge_embeddings = self.node_to_edge(
                node_embeddings,
                undirected_edges,
            )
            probabilities = self.edge_classifier(directional_edge_embeddings)

        # f_r: Thresholding + GPU/CPU message-passing CCL rounding (pg 8)
        rounding: RoundingResult | None = None
        if do_round:
            rounding = self.rounder(
                num_nodes,
                undirected_edges,
                probabilities,
                edge_weights=undirected_edge_weights,
            )

        return MulticutOutput(
            probabilities=probabilities,
            node_embeddings=node_embeddings,
            rounding=rounding,
        )

    def forward_graph(
        self,
        graph: MulticutGraph,
        *,
        round_solution: bool | None = None,
    ) -> MulticutOutput:
        """Convenience wrapper accepting a :class:`MulticutGraph` directly."""

        if graph.undirected_edges is None:
            raise ValueError(
                "graph.undirected_edges is required for edge classification and rounding. "
                "Construct the graph via build_multicut_graph(), graph_from_dict(), "
                "load_multicut_graphs_from_npz(), or batch_multicut_graphs()."
            )
        return self.forward(
            graph.num_nodes,
            graph.edge_index,
            graph.edge_weights,
            graph.undirected_edges,
            round_solution=round_solution,
            undirected_edge_weights=graph.undirected_edge_weights,
        )

    def predict_probabilities(self, graph: MulticutGraph) -> Tensor:
        """Return differentiable edge cut probabilities ``y_hat in [0, 1]^|E|`` without rounding."""

        return self.forward_graph(graph, round_solution=False).probabilities


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a full Section 3.1 Multicut Neural Network forward pass "
            "(f_e -> f_c -> f_r) with debug logging."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help=(
            "Optional path to an IrisMP/RandomMP .npz split (e.g. dataset/irismp_test.npz). "
            "When omitted, runs on the Figure 2(b) 4-node toy graph from page 6."
        ),
    )
    parser.add_argument("--num-graphs", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_IRIS_DEPTH)
    parser.add_argument("--no-batch-norm", action="store_true")
    parser.add_argument("--threshold", type=float, default=DEFAULT_CUT_THRESHOLD)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING"),
        default="DEBUG",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="[%(levelname)s] %(name)s: %(message)s",
    )
    torch.manual_seed(args.seed)

    if args.dataset is None:
        logger.info("Running full Section 3.1 diagnostic pass on Figure 2(b) toy graph.")
        graph = _build_fig2_example_graph()
    else:
        graphs = load_multicut_graphs_from_npz(args.dataset, limit=args.num_graphs)
        graph = graphs[0] if len(graphs) == 1 else batch_multicut_graphs(graphs)

    model = MulticutNeuralNetwork(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        use_batch_norm=not args.no_batch_norm,
        cut_threshold=args.threshold,
    )
    model.eval()
    with torch.no_grad():
        output = model.forward_graph(graph, round_solution=True)

    assert output.rounding is not None
    logger.info(
        "Section 3.1 forward pass succeeded: y_hat=%s, feasible_cuts=%d/%d, "
        "components=%d, reinstated=%d, ccl_iters=%d",
        tuple(output.probabilities.shape),
        int(output.rounding.feasible_labels.sum().item()),
        output.probabilities.shape[0],
        output.rounding.num_components,
        output.rounding.num_reinstated,
        output.rounding.ccl_iterations,
    )
