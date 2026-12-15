"""Section 3.1 Edge Representation Mapping: Signed Edge-Weighted GCN (Jung & Keuper, 2022).

Implements pages 6-8 (Formulas 5-8) of:
    "Learning to solve Minimum Cost Multicuts efficiently using Edge-Weighted
    Graph Convolutional Neural Networks" (arXiv:2204.01366v1).

Implemented components:
    1. Undirected-to-directed graph preparation and batching utilities compatible
       with the ``irismp_*.npz`` and ``randommp_*.npz`` datasets.
    2. **Node Feature Initialization (Formula 8)**:
           x_u = (sum_{v in N+(u)} w_{u,v}, sum_{v in N-(u)} w_{u,v}) in R^2
       with h_u^(0) = x_u.
    3. **Signed Normalized Graph Laplacian (Formula 6)**:
           L_bar[v, u] = (D_bar^(-1/2) W_tilde D_bar^(-1/2))_[v, u]
                       = w_{v, u} / sqrt(deg_bar(u) * deg_bar(v))
       where deg_bar(u) = sum_{v in N(u)} |w_{u, v}|.
    4. **Signed Edge-Weighted GCN Update (Formulas 5 & 7)**:
           h_u^(t) = g_theta^(t)(
               h_u^(t-1)
               + sum_{v in N(u)} w_{v, u} * (deg_bar(u) * deg_bar(v))^(-1/2) * h_v^(t-1)
           )
       supporting ``GCN_W_BN`` (default, with BatchNorm1d), ``GCN_W`` (without
       BatchNorm1d), and the Table 3 ablation flags.

Set logging level to ``logging.DEBUG`` to inspect detailed per-step tensor
statistics for node initialization, signed Laplacian normalization, message
passing, and each GCN layer.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Literal, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn


logger = logging.getLogger(__name__)

DEFAULT_HIDDEN_DIM = 128
DEFAULT_IRIS_DEPTH = 12
DEFAULT_RANDOM_DEPTH = 20

ActivationName = Literal["relu", "leaky_relu", "elu", "none"]


@dataclass(frozen=True)
class MulticutGraph:
    """Directed edge-list representation of an undirected signed multicut graph.

    Attributes:
        num_nodes: Number of vertices ``|V|`` in the graph (or disjoint union batch).
        edge_index: Directed edge indices of shape ``(2, E_dir)`` with ``src = edge_index[0]``
            and ``dst = edge_index[1]`` (messages flow ``src -> dst``, i.e. ``v -> u``).
        edge_weights: Real-valued signed edge weights of shape ``(E_dir,)`` matching
            ``edge_index``.
        undirected_edges: Optional original undirected edges ``(E, 2)`` with ``u < v``.
        undirected_edge_weights: Optional original undirected edge weights ``(E,)``.
        batch: Optional node-to-graph assignment vector of shape ``(num_nodes,)`` for
            batched graphs.
    """

    num_nodes: int
    edge_index: Tensor
    edge_weights: Tensor
    undirected_edges: Tensor | None = None
    undirected_edge_weights: Tensor | None = None
    batch: Tensor | None = None


def _tensor_stats(tensor: Tensor) -> str:
    """Format compact summary statistics for a floating-point tensor."""

    detached = tensor.detach()
    if detached.numel() == 0:
        return f"shape={tuple(detached.shape)} (empty)"
    as_float = detached.float()
    finite_mask = torch.isfinite(as_float)
    n_nonfinite = int((~finite_mask).sum().item())
    min_val = float(as_float.min().item())
    max_val = float(as_float.max().item())
    mean_val = float(as_float.mean().item())
    std_val = float(as_float.std(unbiased=False).item())
    nonfinite_str = f", non_finite={n_nonfinite}" if n_nonfinite > 0 else ""
    return (
        f"shape={tuple(detached.shape)}, dtype={detached.dtype}, "
        f"min={min_val:.4f}, max={max_val:.4f}, mean={mean_val:.4f}, "
        f"std={std_val:.4f}{nonfinite_str}"
    )


def _validate_directed_graph(
    num_nodes: int,
    edge_index: Tensor,
    edge_weights: Tensor,
    *,
    allow_self_loops: bool = False,
) -> tuple[Tensor, Tensor]:
    """Validate shapes, dtypes, and index bounds for a directed edge list."""

    if num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative, got {num_nodes}")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"edge_index must have shape (2, E_dir), got {tuple(edge_index.shape)}"
        )
    if edge_index.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"edge_index must be an integer tensor, got {edge_index.dtype}")
    if edge_weights.ndim != 1 or edge_weights.shape[0] != edge_index.shape[1]:
        raise ValueError(
            "edge_weights must have shape (E_dir,) matching edge_index.shape[1], "
            f"got {tuple(edge_weights.shape)} vs {edge_index.shape[1]}"
        )
    if not torch.is_floating_point(edge_weights):
        raise TypeError(
            f"edge_weights must be a floating-point tensor, got {edge_weights.dtype}"
        )

    edge_index_long = edge_index.long()
    if edge_index_long.numel() > 0:
        min_idx = int(edge_index_long.min().item())
        max_idx = int(edge_index_long.max().item())
        if min_idx < 0 or max_idx >= num_nodes:
            raise ValueError(
                f"edge_index contains node indices outside [0, {num_nodes - 1}]: "
                f"min={min_idx}, max={max_idx}"
            )
        if not allow_self_loops and bool((edge_index_long[0] == edge_index_long[1]).any().item()):
            raise ValueError(
                "edge_index contains self-loops; Formula (6)-(7) exclude self-loops "
                "from N(u) and add h_u^(t-1) explicitly."
            )
    return edge_index_long, edge_weights


def to_directed_edges(
    edges: Tensor | np.ndarray,
    edge_weights: Tensor | np.ndarray,
    *,
    num_nodes: int | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Convert undirected edges ``(E, 2)`` into symmetric directed ``(2, 2E)`` edges.

    Each undirected edge ``(u, v)`` with weight ``w_{u,v}`` yields two directed
    edges ``u -> v`` and ``v -> u`` with the same weight ``w_{u,v}``.
    """

    edges_t = torch.as_tensor(edges, dtype=torch.long, device=device)
    weights_t = torch.as_tensor(edge_weights, dtype=dtype, device=device)

    if edges_t.ndim != 2 or edges_t.shape[1] != 2:
        raise ValueError(f"edges must have shape (E, 2), got {tuple(edges_t.shape)}")
    if weights_t.ndim != 1 or weights_t.shape[0] != edges_t.shape[0]:
        raise ValueError(
            f"edge_weights must have shape ({edges_t.shape[0]},), got {tuple(weights_t.shape)}"
        )
    if edges_t.shape[0] > 0 and bool((edges_t[:, 0] == edges_t[:, 1]).any().item()):
        raise ValueError("Undirected multicut graphs must be simple (no self-loops).")

    u = edges_t[:, 0]
    v = edges_t[:, 1]
    src = torch.cat([u, v], dim=0)
    dst = torch.cat([v, u], dim=0)
    edge_index = torch.stack([src, dst], dim=0)
    directed_weights = torch.cat([weights_t, weights_t], dim=0)

    if num_nodes is not None:
        _validate_directed_graph(num_nodes, edge_index, directed_weights)

    if logger.isEnabledFor(logging.DEBUG):
        n_pos = int((weights_t > 0).sum().item())
        n_neg = int((weights_t < 0).sum().item())
        n_zero = int((weights_t == 0).sum().item())
        logger.debug(
            "Converted undirected graph to directed edges: num_nodes=%s, "
            "|E_undir|=%d -> |E_dir|=%d (pos=%d, neg=%d, zero=%d), weights=[%s]",
            num_nodes if num_nodes is not None else "inferred",
            edges_t.shape[0],
            edge_index.shape[1],
            n_pos,
            n_neg,
            n_zero,
            _tensor_stats(weights_t),
        )

    return edge_index, directed_weights


def build_multicut_graph(
    num_nodes: int,
    edges: Tensor | np.ndarray,
    edge_weights: Tensor | np.ndarray,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> MulticutGraph:
    """Create a :class:`MulticutGraph` from an undirected edge list ``(E, 2)``."""

    undir_edges = torch.as_tensor(edges, dtype=torch.long, device=device)
    undir_weights = torch.as_tensor(edge_weights, dtype=dtype, device=device)
    edge_index, directed_weights = to_directed_edges(
        undir_edges,
        undir_weights,
        num_nodes=num_nodes,
        dtype=dtype,
        device=device,
    )
    batch = torch.zeros(num_nodes, dtype=torch.long, device=edge_index.device)
    return MulticutGraph(
        num_nodes=num_nodes,
        edge_index=edge_index,
        edge_weights=directed_weights,
        undirected_edges=undir_edges,
        undirected_edge_weights=undir_weights,
        batch=batch,
    )


def graph_from_dict(
    graph_dict: Mapping[str, np.ndarray],
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> MulticutGraph:
    """Build a :class:`MulticutGraph` from an IrisMP / RandomMP archive dictionary."""

    if "edges" not in graph_dict or "edge_weights" not in graph_dict:
        raise KeyError("graph_dict must contain 'edges' and 'edge_weights' entries")
    if "num_nodes" in graph_dict:
        num_nodes = int(graph_dict["num_nodes"])
    elif "nodes" in graph_dict:
        num_nodes = int(len(graph_dict["nodes"]))
    else:
        edges_arr = np.asarray(graph_dict["edges"])
        num_nodes = int(edges_arr.max()) + 1 if edges_arr.size > 0 else 0

    return build_multicut_graph(
        num_nodes=num_nodes,
        edges=graph_dict["edges"],
        edge_weights=graph_dict["edge_weights"],
        dtype=dtype,
        device=device,
    )


def load_multicut_graphs_from_npz(
    path: str | Path,
    *,
    limit: int | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> list[MulticutGraph]:
    """Load one or more multicut instances from an ``irismp_*.npz`` or ``randommp_*.npz`` file."""

    path = Path(path)
    with np.load(path, allow_pickle=True) as archive:
        raw_graphs = archive["graphs"]
        if limit is not None:
            raw_graphs = raw_graphs[:limit]
        graphs = [graph_from_dict(item, dtype=dtype, device=device) for item in raw_graphs]

    logger.debug("Loaded %d multicut graph(s) from '%s'", len(graphs), path)
    return graphs


def batch_multicut_graphs(graphs: Sequence[MulticutGraph]) -> MulticutGraph:
    """Combine multiple :class:`MulticutGraph` instances into one disjoint-union batch."""

    if not graphs:
        raise ValueError("Cannot batch an empty sequence of graphs")

    device = graphs[0].edge_index.device
    dtype = graphs[0].edge_weights.dtype

    edge_indices: list[Tensor] = []
    edge_weights: list[Tensor] = []
    undir_edges: list[Tensor] = []
    undir_weights: list[Tensor] = []
    batch_ids: list[Tensor] = []
    has_undir = all(
        g.undirected_edges is not None and g.undirected_edge_weights is not None
        for g in graphs
    )

    node_offset = 0
    for graph_idx, graph in enumerate(graphs):
        edge_indices.append(graph.edge_index.to(device) + node_offset)
        edge_weights.append(graph.edge_weights.to(device=device, dtype=dtype))
        if has_undir:
            assert graph.undirected_edges is not None
            assert graph.undirected_edge_weights is not None
            undir_edges.append(graph.undirected_edges.to(device) + node_offset)
            undir_weights.append(graph.undirected_edge_weights.to(device=device, dtype=dtype))
        batch_ids.append(
            torch.full((graph.num_nodes,), graph_idx, dtype=torch.long, device=device)
        )
        node_offset += graph.num_nodes

    batched = MulticutGraph(
        num_nodes=node_offset,
        edge_index=torch.cat(edge_indices, dim=1),
        edge_weights=torch.cat(edge_weights, dim=0),
        undirected_edges=torch.cat(undir_edges, dim=0) if has_undir else None,
        undirected_edge_weights=torch.cat(undir_weights, dim=0) if has_undir else None,
        batch=torch.cat(batch_ids, dim=0),
    )

    logger.debug(
        "Batched %d graphs: total_nodes=%d, total_dir_edges=%d",
        len(graphs),
        batched.num_nodes,
        batched.edge_index.shape[1],
    )
    return batched


def initialize_node_features(
    num_nodes: int,
    edge_index: Tensor,
    edge_weights: Tensor,
) -> Tensor:
    """Compute initial 2-D node features ``x_u = h_u^(0)`` per Formula (8).

    Formula (8) (Section 3.1, pg 8):
        x_u = (sum_{v in N+(u)} w_{u,v},  sum_{v in N-(u)} w_{u,v})

    where ``N+(u)`` are neighbors connected via positive edges (``w_{u,v} > 0``)
    and ``N-(u)`` are neighbors connected via negative edges (``w_{u,v} < 0``).
    Note that the second component sums the signed negative weights directly and
    is therefore non-positive (``<= 0``).

    Args:
        num_nodes: Total number of nodes ``|V|``.
        edge_index: Directed edge indices of shape ``(2, E_dir)`` with
            ``edge_index[0]`` = source ``v`` and ``edge_index[1]`` = target ``u``.
        edge_weights: Signed edge weights ``w_{v,u}`` of shape ``(E_dir,)``.

    Returns:
        Tensor of shape ``(num_nodes, 2)`` containing ``[pos_deg, neg_deg]`` per node.
    """

    edge_index, edge_weights = _validate_directed_graph(num_nodes, edge_index, edge_weights)
    dst = edge_index[1]

    pos_weights = torch.clamp(edge_weights, min=0.0)
    neg_weights = torch.clamp(edge_weights, max=0.0)

    pos_degree = torch.zeros(
        num_nodes, dtype=edge_weights.dtype, device=edge_weights.device
    )
    neg_degree = torch.zeros(
        num_nodes, dtype=edge_weights.dtype, device=edge_weights.device
    )
    pos_degree.index_add_(0, dst, pos_weights)
    neg_degree.index_add_(0, dst, neg_weights)

    node_features = torch.stack([pos_degree, neg_degree], dim=1)

    if logger.isEnabledFor(logging.DEBUG):
        zero_pos = int((pos_degree == 0).sum().item())
        zero_neg = int((neg_degree == 0).sum().item())
        sample_count = min(5, num_nodes)
        sample_vals = (
            node_features[:sample_count].detach().cpu().tolist() if sample_count > 0 else []
        )
        logger.debug(
            "[Formula 8] Initialized node features h^(0) = x_u: %s | "
            "pos_sum=[%s] (zero_nodes=%d) | neg_sum=[%s] (zero_nodes=%d) | "
            "first_%d=%s",
            _tensor_stats(node_features),
            _tensor_stats(pos_degree),
            zero_pos,
            _tensor_stats(neg_degree),
            zero_neg,
            sample_count,
            [[round(v, 4) for v in row] for row in sample_vals],
        )

    return node_features


def compute_signed_normalized_laplacian(
    num_nodes: int,
    edge_index: Tensor,
    edge_weights: Tensor,
    *,
    use_edge_weights: bool = True,
    use_signed_norm: bool = True,
) -> tuple[Tensor, Tensor]:
    """Compute signed node degrees and edge normalization coefficients per Formula (6).

    Formula (6) (Section 3.1, pg 7):
        deg_bar(u) = sum_{v in N(u)} |w_{u,v}|
        L_bar[v, u] = w_{v, u} / sqrt(deg_bar(u) * deg_bar(v))

    To also support the Table 3 ablation study:
        - ``use_edge_weights=True,  use_signed_norm=True``  -> Eq. (6)-(7) (``GCN_W``)
        - ``use_edge_weights=True,  use_signed_norm=False`` -> ``w_{v,u}`` (unnormalized)
        - ``use_edge_weights=False, use_signed_norm=True``  -> ``(deg_bar(u) * deg_bar(v))^(-1/2)``
        - ``use_edge_weights=False, use_signed_norm=False`` -> ``1.0`` (``- Laplacian``)

    Zero signed degrees (e.g., isolated nodes or all-zero incident weights) safely
    yield a normalization factor of ``0.0`` in both forward and backward passes.

    Args:
        num_nodes: Total number of nodes ``|V|``.
        edge_index: Directed edge indices ``(2, E_dir)`` with ``src=v, dst=u``.
        edge_weights: Signed edge weights ``w_{v,u}`` of shape ``(E_dir,)``.
        use_edge_weights: Multiply messages by signed edge weight ``w_{v,u}``.
        use_signed_norm: Normalize messages by ``(deg_bar(u) * deg_bar(v))^(-1/2)``.

    Returns:
        Tuple ``(laplacian_weights, signed_deg)`` where:
            - ``laplacian_weights`` has shape ``(E_dir,)`` (``L_bar[v, u]`` per directed edge).
            - ``signed_deg`` has shape ``(num_nodes,)`` (``deg_bar(u)`` per node).
    """

    edge_index, edge_weights = _validate_directed_graph(num_nodes, edge_index, edge_weights)
    src, dst = edge_index[0], edge_index[1]

    signed_deg = torch.zeros(
        num_nodes, dtype=edge_weights.dtype, device=edge_weights.device
    )
    signed_deg.index_add_(0, dst, edge_weights.abs())

    if use_signed_norm:
        # Autograd-safe inverse square root: avoids NaN gradients when signed_deg == 0.
        positive_mask = signed_deg > 0
        safe_deg = torch.where(positive_mask, signed_deg, torch.ones_like(signed_deg))
        deg_inv_sqrt = torch.where(
            positive_mask,
            safe_deg.pow(-0.5),
            torch.zeros_like(signed_deg),
        )
        norm = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
    else:
        norm = torch.ones_like(edge_weights)

    if use_edge_weights:
        laplacian_weights = edge_weights * norm
    else:
        laplacian_weights = norm

    if logger.isEnabledFor(logging.DEBUG):
        zero_deg_nodes = int((signed_deg == 0).sum().item())
        n_pos = int((laplacian_weights > 0).sum().item())
        n_neg = int((laplacian_weights < 0).sum().item())
        logger.debug(
            "[Formula 6] Signed normalized Laplacian (use_edge_weights=%s, "
            "use_signed_norm=%s): deg_bar=[%s] (zero_deg_nodes=%d) | "
            "L_bar[v,u]=[%s] (pos=%d, neg=%d)",
            use_edge_weights,
            use_signed_norm,
            _tensor_stats(signed_deg),
            zero_deg_nodes,
            _tensor_stats(laplacian_weights),
            n_pos,
            n_neg,
        )

    return laplacian_weights, signed_deg


def _make_activation(activation: ActivationName) -> nn.Module | None:
    """Instantiate an activation module by name."""

    if activation == "relu":
        return nn.ReLU()
    if activation == "leaky_relu":
        return nn.LeakyReLU()
    if activation == "elu":
        return nn.ELU()
    if activation == "none":
        return None
    raise ValueError(
        f"Unsupported activation {activation!r}; expected one of "
        "('relu', 'leaky_relu', 'elu', 'none')."
    )


class SignedGCNLayer(nn.Module):
    """Single Signed Edge-Weighted GCN layer implementing Formulas (5)-(7).

    Update rule (Formula 7, pg 7):
        h_u^(t) = g_theta^(t)(
            h_u^(t-1)
            + sum_{v in N(u)} w_{v,u} * (deg_bar(u) * deg_bar(v))^(-1/2) * h_v^(t-1)
        )

    where ``g_theta^(t)`` applies a learnable linear projection followed by
    optional ``BatchNorm1d`` (``GCN_W_BN``) and optional non-linear activation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        use_edge_weights: bool = True,
        use_signed_norm: bool = True,
        use_batch_norm: bool = True,
        activation: ActivationName = "relu",
        bias: bool = True,
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(
                f"in_channels and out_channels must be positive, got ({in_channels}, {out_channels})"
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_edge_weights = use_edge_weights
        self.use_signed_norm = use_signed_norm
        self.use_batch_norm = use_batch_norm
        self.activation_name: ActivationName = activation
        self.layer_idx = layer_idx

        self.linear = nn.Linear(in_channels, out_channels, bias=bias)
        self.batch_norm = nn.BatchNorm1d(out_channels) if use_batch_norm else None
        self.activation = _make_activation(activation)

    def forward(
        self,
        h: Tensor,
        edge_index: Tensor,
        edge_weights: Tensor,
        *,
        laplacian_weights: Tensor | None = None,
    ) -> Tensor:
        """Run one message-passing and node-update step (Formula 7).

        Args:
            h: Node embeddings ``h^(t-1)`` of shape ``(N, in_channels)``.
            edge_index: Directed edges ``(2, E_dir)`` with ``src=v, dst=u``.
            edge_weights: Signed edge weights ``w_{v,u}`` of shape ``(E_dir,)``.
            laplacian_weights: Optional precomputed ``L_bar[v, u]`` of shape ``(E_dir,)``.

        Returns:
            Updated node embeddings ``h^(t)`` of shape ``(N, out_channels)``.
        """

        if h.ndim != 2 or h.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected h of shape (N, {self.in_channels}), got {tuple(h.shape)}"
            )
        num_nodes = h.shape[0]
        edge_index, edge_weights = _validate_directed_graph(
            num_nodes, edge_index, edge_weights
        )

        if laplacian_weights is None:
            laplacian_weights, _ = compute_signed_normalized_laplacian(
                num_nodes,
                edge_index,
                edge_weights,
                use_edge_weights=self.use_edge_weights,
                use_signed_norm=self.use_signed_norm,
            )
        elif laplacian_weights.ndim != 1 or laplacian_weights.shape[0] != edge_index.shape[1]:
            raise ValueError(
                "laplacian_weights must have shape (E_dir,) matching edge_index, "
                f"got {tuple(laplacian_weights.shape)} vs {edge_index.shape[1]}"
            )

        src, dst = edge_index[0], edge_index[1]

        # Neighborhood aggregation: sum_{v in N(u)} L_bar[v, u] * h_v^(t-1)
        # For very large graphs at inference time (no grad), chunk edge messages to
        # keep peak memory O(N*F + chunk*F) instead of O(|E|*F) with identical math.
        num_dir_edges = int(edge_index.shape[1])
        neighbor_agg = torch.zeros_like(h)
        messages: Tensor | None = None
        if not torch.is_grad_enabled() and num_dir_edges > 200_000:
            chunk_size = 131_072
            for start in range(0, num_dir_edges, chunk_size):
                end = min(start + chunk_size, num_dir_edges)
                chunk_msg = laplacian_weights[start:end].unsqueeze(-1) * h[src[start:end]]
                neighbor_agg.index_add_(0, dst[start:end], chunk_msg)
            # Self-connection + aggregated neighbor messages (Formula 5 & 7), in-place
            combined = neighbor_agg.add_(h)
        else:
            # Anisotropic signed messages: L_bar[v, u] * h_v^(t-1)
            messages = laplacian_weights.unsqueeze(-1) * h[src]
            neighbor_agg.index_add_(0, dst, messages)
            # Self-connection + aggregated neighbor messages (Formula 5 & 7)
            combined = h + neighbor_agg

        # Parameterized node update g_theta^(t)
        out = self.linear(combined)
        if self.batch_norm is not None:
            out = self.batch_norm(out)
        if self.activation is not None:
            out = self.activation(out)

        if logger.isEnabledFor(logging.DEBUG):
            layer_tag = f"t={self.layer_idx}" if self.layer_idx is not None else "layer"
            in_norm = float(h.detach().float().norm(dim=-1).mean().item()) if num_nodes > 0 else 0.0
            out_norm = float(out.detach().float().norm(dim=-1).mean().item()) if num_nodes > 0 else 0.0
            logger.debug(
                "[Formula 7 | %s] (%d -> %d, bn=%s, act=%s) | "
                "h_in=[%s, mean_l2=%.4f] | msgs=[%s] | agg=[%s] | "
                "self+agg=[%s] | h_out=[%s, mean_l2=%.4f]",
                layer_tag,
                self.in_channels,
                self.out_channels,
                self.use_batch_norm,
                self.activation_name,
                _tensor_stats(h),
                in_norm,
                _tensor_stats(messages) if messages is not None else "chunked",
                _tensor_stats(neighbor_agg),
                _tensor_stats(combined),
                _tensor_stats(out),
                out_norm,
            )

        return out


class EdgeRepresentationGCN(nn.Module):
    """Multi-layer Signed Edge-Weighted GCN backbone (Section 3.1, Formulas 5-8).

    Given a multicut graph ``(G, w)`` with no input node features:
        1. Initializes node features ``h^(0) = x_u in R^2`` via Formula (8).
        2. Computes the signed normalized graph Laplacian ``L_bar`` via Formula (6).
        3. Applies ``num_layers`` stacked :class:`SignedGCNLayer` modules via Formula (7)
           to produce learned node representations ``h^(T) in R^(|V| x hidden_dim)``.

    Default hyperparameters match Jung & Keuper (2022) Section 4.1 / Table 1:
        - ``hidden_dim = 128``
        - ``num_layers = 12`` (IrisMP) or ``20`` (RandomMP)
        - ``use_batch_norm = True`` (``GCN_W_BN``)
        - ``final_activation = False`` so final node embeddings live freely in ``R^F``
          (allowing negative entries and full ``[-1, 1]`` cosine similarities as in
          Figs. 1 & 13-16).
    """

    def __init__(
        self,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        num_layers: int = DEFAULT_IRIS_DEPTH,
        *,
        use_edge_weights: bool = True,
        use_signed_norm: bool = True,
        use_batch_norm: bool = True,
        activation: ActivationName = "relu",
        final_activation: bool = False,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        self.in_channels = 2  # Formula (8): (sum positive weights, sum negative weights)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_edge_weights = use_edge_weights
        self.use_signed_norm = use_signed_norm
        self.use_batch_norm = use_batch_norm
        self.activation_name: ActivationName = activation
        self.final_activation = final_activation

        layers: list[SignedGCNLayer] = []
        for idx in range(num_layers):
            in_ch = self.in_channels if idx == 0 else hidden_dim
            is_last = idx == num_layers - 1
            layer_act: ActivationName = (
                activation if (not is_last or final_activation) else "none"
            )
            layers.append(
                SignedGCNLayer(
                    in_channels=in_ch,
                    out_channels=hidden_dim,
                    use_edge_weights=use_edge_weights,
                    use_signed_norm=use_signed_norm,
                    use_batch_norm=use_batch_norm,
                    activation=layer_act,
                    bias=bias,
                    layer_idx=idx + 1,
                )
            )
        self.layers = nn.ModuleList(layers)

        logger.debug(
            "Initialized EdgeRepresentationGCN: in_channels=%d, hidden_dim=%d, "
            "num_layers=%d, use_edge_weights=%s, use_signed_norm=%s, "
            "use_batch_norm=%s, activation=%s, final_activation=%s",
            self.in_channels,
            self.hidden_dim,
            self.num_layers,
            self.use_edge_weights,
            self.use_signed_norm,
            self.use_batch_norm,
            self.activation_name,
            self.final_activation,
        )

    def forward(
        self,
        num_nodes: int,
        edge_index: Tensor,
        edge_weights: Tensor,
        *,
        initial_node_features: Tensor | None = None,
        return_intermediates: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """Compute node representations ``h^(T)`` for a signed multicut graph.

        Args:
            num_nodes: Number of nodes ``|V|`` in the graph (or batch).
            edge_index: Directed edges ``(2, E_dir)`` with ``src=v, dst=u``.
            edge_weights: Signed edge weights ``w_{v,u}`` of shape ``(E_dir,)``.
            initial_node_features: Optional custom ``h^(0)`` of shape ``(N, 2)``.
                When ``None`` (default), computed automatically via Formula (8).
            return_intermediates: If ``True``, also return a dictionary containing
                ``node_features_0``, ``signed_degree``, and ``laplacian_weights``.

        Returns:
            Node embeddings ``h^(T)`` of shape ``(num_nodes, hidden_dim)``, or
            ``(h, intermediates)`` when ``return_intermediates=True``.
        """

        edge_index, edge_weights = _validate_directed_graph(
            num_nodes, edge_index, edge_weights
        )

        logger.debug(
            "Starting EdgeRepresentationGCN forward pass: |V|=%d, |E_dir|=%d, "
            "training=%s, device=%s",
            num_nodes,
            edge_index.shape[1],
            self.training,
            edge_weights.device,
        )

        # Formula (8): Node initialization from positive and negative incident edge weights.
        if initial_node_features is None:
            h0 = initialize_node_features(num_nodes, edge_index, edge_weights)
        else:
            if initial_node_features.shape != (num_nodes, self.in_channels):
                raise ValueError(
                    f"initial_node_features must have shape ({num_nodes}, {self.in_channels}), "
                    f"got {tuple(initial_node_features.shape)}"
                )
            h0 = initial_node_features
            logger.debug(
                "[Formula 8] Using caller-supplied initial node features: %s",
                _tensor_stats(h0),
            )

        # Formula (6): Signed normalized graph Laplacian (shared across all T layers).
        laplacian_weights, signed_deg = compute_signed_normalized_laplacian(
            num_nodes,
            edge_index,
            edge_weights,
            use_edge_weights=self.use_edge_weights,
            use_signed_norm=self.use_signed_norm,
        )

        # Formulas (5) & (7): Stacked signed edge-weighted GCN layers.
        h = h0
        for layer in self.layers:
            h = layer(
                h,
                edge_index,
                edge_weights,
                laplacian_weights=laplacian_weights,
            )

        if logger.isEnabledFor(logging.DEBUG):
            cos_summary = ""
            if 2 <= num_nodes <= 512:
                normalized = nn.functional.normalize(h.detach().float(), p=2, dim=-1, eps=1e-12)
                sim_matrix = normalized @ normalized.T
                off_diag_mask = ~torch.eye(num_nodes, dtype=torch.bool, device=sim_matrix.device)
                off_diag = sim_matrix[off_diag_mask]
                cos_summary = (
                    f" | pairwise_cos_sim(min={float(off_diag.min().item()):.4f}, "
                    f"mean={float(off_diag.mean().item()):.4f}, "
                    f"max={float(off_diag.max().item()):.4f})"
                )
            logger.debug(
                "Completed EdgeRepresentationGCN forward pass (%d layers): "
                "h^(%d)=[%s]%s",
                self.num_layers,
                self.num_layers,
                _tensor_stats(h),
                cos_summary,
            )

        if return_intermediates:
            return h, {
                "node_features_0": h0,
                "signed_degree": signed_deg,
                "laplacian_weights": laplacian_weights,
            }
        return h

    def forward_graph(
        self,
        graph: MulticutGraph,
        *,
        return_intermediates: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """Convenience wrapper accepting a :class:`MulticutGraph` directly."""

        return self.forward(
            graph.num_nodes,
            graph.edge_index,
            graph.edge_weights,
            return_intermediates=return_intermediates,
        )


def _build_fig2_example_graph(dtype: torch.dtype = torch.float32) -> MulticutGraph:
    """Construct the 4-node signed graph from Figure 2(b) (pg 6) of the paper.

    Nodes: 0=A, 1=B, 2=C, 3=D
    Edges: (A,B)=+1, (A,C)=+1, (A,D)=-1, (B,C)=+2, (C,D)=-2.
    """

    edges = np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64)
    weights = np.asarray([1.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float64)
    return build_multicut_graph(num_nodes=4, edges=edges, edge_weights=weights, dtype=dtype)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a diagnostic forward pass of the Section 3.1 Signed Edge-Weighted GCN "
            "(Formulas 5-8) with debug logging."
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
    parser.add_argument("--num-graphs", type=int, default=1, help="Number of graphs to batch from --dataset.")
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_IRIS_DEPTH)
    parser.add_argument("--no-batch-norm", action="store_true", help="Run GCN_W instead of GCN_W_BN.")
    parser.add_argument("--no-edge-weights", action="store_true", help="Ablation: disable w_{v,u} weighting.")
    parser.add_argument("--no-signed-norm", action="store_true", help="Ablation: disable signed Laplacian norm.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING"),
        default="DEBUG",
        help="Logging verbosity (default: DEBUG).",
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
        logger.info("Running diagnostic forward pass on Figure 2(b) toy graph (pg 6).")
        graph = _build_fig2_example_graph()
    else:
        graphs = load_multicut_graphs_from_npz(args.dataset, limit=args.num_graphs)
        graph = graphs[0] if len(graphs) == 1 else batch_multicut_graphs(graphs)

    model = EdgeRepresentationGCN(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        use_edge_weights=not args.no_edge_weights,
        use_signed_norm=not args.no_signed_norm,
        use_batch_norm=not args.no_batch_norm,
    )
    model.eval()
    with torch.no_grad():
        embeddings = model.forward_graph(graph)
    logger.info(
        "Forward pass succeeded: output node embeddings shape=%s",
        tuple(embeddings.shape),
    )
