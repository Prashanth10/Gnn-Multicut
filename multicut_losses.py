"""Section 3.1 Training Losses: BCE Loss, Chordless Cycles cc(G, l), and CCL (Formula 9).

Implements pages 8-9 (Training & Cycle Consistency Loss) and Appendix H (alpha
schedule, pg 31) of Jung & Keuper (2022):
    "Learning to solve Minimum Cost Multicuts efficiently using Edge-Weighted
    Graph Convolutional Neural Networks" (arXiv:2204.01366v1).

Implemented components:
    1. **Chordless Cycle Enumeration ``cc(G, l)``** (:func:`extract_chordless_cycles`,
       :func:`batch_chordless_cycles`):
       Enumerates all chordless (induced) cycles of length ``3 <= k <= l`` in an
       undirected simple graph ``G``, returning edge-index tensors grouped by cycle
       length ``k`` for fast vectorized GPU evaluation. Reuses precomputed
       ``triangles`` on complete graphs (IrisMP) and uses ``networkx.chordless_cycles``
       for general sparse graphs (RandomMP, ``l <= 8``).
    2. **Binary Cross Entropy Loss (``L_BCE``)** (:class:`BinaryCrossEntropyMulticutLoss`):
       Supervised BCE loss comparing predicted cut probabilities ``y_hat in [0, 1]^|E|``
       against the exact optimal multicut labels ``y_tilde in {0, 1}^|E|``.
    3. **Cycle Consistency Loss (``L_CCL``, Formula 9)** (:class:`CycleConsistencyLoss`):
           L_CCL = alpha * sum_{C in cc(G, l)} sum_{e in C}
                       y_hat_e * prod_{e' in C \\ {e}} (1 - y_hat_{e'})
       with the paper's practical cut-edge condition (pg 9): only terms with
       ``y_hat_e >= 0.5`` are included when ``only_cut_edges=True`` (default).
       Leave-one-out products ``prod_{e' != e} (1 - y_hat_{e'})`` are computed via
       division-free prefix-suffix products so forward and backward passes remain
       exact and finite even when ``y_hat_e in {0.0, 1.0}``.
    4. **Combined Training Loss (``L = L_BCE + L_CCL``)** (:class:`MulticutLoss`)
       and **Piecewise Linear Alpha Schedule** (:class:`AlphaSchedule`, Appendix H).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Literal, Mapping, Sequence

import networkx as nx
import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from edge_representation_gcn import _tensor_stats


logger = logging.getLogger(__name__)

DEFAULT_CUT_THRESHOLD: float = 0.5
DEFAULT_BCE_EPS: float = 1e-7
DEFAULT_IRIS_ALPHA: float = 0.001
DEFAULT_IRIS_MAX_CYCLE_LENGTH: int = 3
DEFAULT_RANDOM_ALPHA: float = 0.01
DEFAULT_RANDOM_MAX_CYCLE_LENGTH: int = 8

CCLReduction = Literal["mean_graph", "sum"]


@dataclass(frozen=True)
class CCLResult:
    """Detailed output of :class:`CycleConsistencyLoss` (Formula 9, pgs 8-9).

    Attributes:
        loss: Differentiable scalar ``L_CCL`` (already multiplied by ``alpha`` and
            reduced according to ``reduction``).
        raw_ccl: Unscaled cycle consistency penalty ``L_CCL / alpha`` (averaged
            per graph when ``reduction='mean_graph'``), useful for logging
            Fig. 17(b) even when ``alpha == 0``.
        alpha: Hyperparameter ``alpha`` applied to this computation.
        active_terms: Number of ``(C, e)`` terms evaluated (with ``y_hat_e >= 0.5``
            when ``only_cut_edges=True``).
        total_cycles: Total number of chordless cycles considered across all lengths.
        per_length_raw: Unscaled penalty broken down by cycle length ``k``.
    """

    loss: Tensor
    raw_ccl: float
    alpha: float
    active_terms: int
    total_cycles: int
    per_length_raw: dict[int, float]


@dataclass(frozen=True)
class LossBreakdown:
    """Combined Section 3.1 training loss ``L = L_BCE + L_CCL`` and diagnostics."""

    total_loss: Tensor
    bce_loss: Tensor
    ccl_loss: Tensor
    raw_ccl: float
    alpha: float
    active_cycle_terms: int
    total_cycles: int


def _extract_triangles_fast(
    num_nodes: int,
    edges_np: np.ndarray,
) -> np.ndarray:
    """Enumerate all triangles (3-cycles) as edge-index triples ``(M_3, 3)``."""

    if num_nodes < 3 or edges_np.shape[0] < 3:
        return np.empty((0, 3), dtype=np.int64)

    # Orient adjacency toward higher-index neighbors so each triangle (u < v < w) is visited once.
    higher_adj: list[dict[int, int]] = [{} for _ in range(num_nodes)]
    for e_idx, (a, b) in enumerate(edges_np.tolist()):
        u, v = (a, b) if a < b else (b, a)
        higher_adj[u][v] = e_idx

    triangles: list[tuple[int, int, int]] = []
    for u in range(num_nodes):
        nbrs_u = higher_adj[u]
        if len(nbrs_u) < 2:
            continue
        for v, e_uv in nbrs_u.items():
            nbrs_v = higher_adj[v]
            if not nbrs_v:
                continue
            # Intersect smaller dict against larger dict for speed.
            if len(nbrs_u) <= len(nbrs_v):
                for w, e_uw in nbrs_u.items():
                    if w > v:
                        e_vw = nbrs_v.get(w)
                        if e_vw is not None:
                            triangles.append((e_uv, e_uw, e_vw))
            else:
                for w, e_vw in nbrs_v.items():
                    e_uw = nbrs_u.get(w)
                    if e_uw is not None:
                        triangles.append((e_uv, e_uw, e_vw))

    if not triangles:
        return np.empty((0, 3), dtype=np.int64)
    return np.asarray(triangles, dtype=np.int64)


def extract_chordless_cycles(
    num_nodes: int,
    undirected_edges: Tensor | np.ndarray,
    max_length: int,
    *,
    precomputed_triangles: Tensor | np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> dict[int, Tensor]:
    """Enumerate all chordless cycles ``cc(G, l)`` of length ``3 <= k <= max_length``.

    A chordless (induced) cycle ``C = (v_0, ..., v_{k-1})`` has ``k`` edges in ``G``
    and no edge in ``G`` between any non-consecutive pair of vertices in ``C``.
    In a complete graph, every cycle of length ``>= 4`` has chords, so ``cc(G, l)``
    consists strictly of triangles (length 3).

    Args:
        num_nodes: Number of vertices ``|V|`` in ``G``.
        undirected_edges: Undirected simple edges of shape ``(|E|, 2)``.
        max_length: Maximum chordless cycle length ``l`` (e.g., ``3`` for IrisMP,
            ``8`` for RandomMP). Values ``< 3`` yield an empty dict.
        precomputed_triangles: Optional precomputed triangle edge indices of shape
            ``(M_3, 3)`` (as stored in ``irismp_*.npz``). Reused directly whenever
            ``max_length == 3`` or ``G`` is a complete graph.
        device: Target PyTorch device for returned index tensors.

    Returns:
        Dictionary mapping each cycle length ``k in [3, max_length]`` (that has
        at least one cycle) to a ``torch.long`` tensor of shape ``(M_k, k)``
        containing undirected edge indices into ``undirected_edges``.
    """

    if num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative, got {num_nodes}")
    edges_np = (
        undirected_edges.detach().cpu().numpy()
        if isinstance(undirected_edges, Tensor)
        else np.asarray(undirected_edges, dtype=np.int64)
    )
    if edges_np.ndim != 2 or edges_np.shape[1] != 2:
        raise ValueError(f"undirected_edges must have shape (E, 2), got {edges_np.shape}")

    num_edges = int(edges_np.shape[0])
    if max_length < 3 or num_nodes < 3 or num_edges < 3:
        return {}

    if int(edges_np.min()) < 0 or int(edges_np.max()) >= num_nodes:
        raise ValueError(
            f"undirected_edges contains vertex indices outside [0, {num_nodes - 1}]"
        )
    if np.any(edges_np[:, 0] == edges_np[:, 1]):
        raise ValueError("Graph must be simple (no self-loops).")

    is_complete = num_edges == (num_nodes * (num_nodes - 1)) // 2

    # Fast path: only length-3 cycles can exist (either max_length == 3 or complete graph).
    if max_length == 3 or is_complete:
        if precomputed_triangles is not None:
            tri_t = torch.as_tensor(precomputed_triangles, dtype=torch.long, device=device)
            if tri_t.ndim != 2 or tri_t.shape[1] != 3:
                raise ValueError(
                    f"precomputed_triangles must have shape (M, 3), got {tuple(tri_t.shape)}"
                )
            if tri_t.shape[0] == 0:
                return {}
            return {3: tri_t}
        tri_np = _extract_triangles_fast(num_nodes, edges_np)
        if tri_np.shape[0] == 0:
            return {}
        return {3: torch.as_tensor(tri_np, dtype=torch.long, device=device)}

    # General sparse graph path for l > 3 using NetworkX exact chordless_cycles.
    edge_lookup: dict[tuple[int, int], int] = {}
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    for e_idx, (a, b) in enumerate(edges_np.tolist()):
        u, v = (a, b) if a < b else (b, a)
        edge_lookup[(u, v)] = e_idx
        graph.add_edge(u, v)

    grouped: dict[int, list[tuple[int, ...]]] = {}
    for node_cycle in nx.chordless_cycles(graph, length_bound=max_length):
        k = len(node_cycle)
        if k < 3 or k > max_length:
            continue
        edge_cycle = tuple(
            edge_lookup[
                (node_cycle[i], node_cycle[(i + 1) % k])
                if node_cycle[i] < node_cycle[(i + 1) % k]
                else (node_cycle[(i + 1) % k], node_cycle[i])
            ]
            for i in range(k)
        )
        grouped.setdefault(k, []).append(edge_cycle)

    cycles_by_length: dict[int, Tensor] = {
        k: torch.as_tensor(cycle_list, dtype=torch.long, device=device)
        for k, cycle_list in sorted(grouped.items())
    }

    if logger.isEnabledFor(logging.DEBUG):
        summary = {k: int(v.shape[0]) for k, v in cycles_by_length.items()}
        logger.debug(
            "[cc(G, l=%d)] Extracted %d chordless cycle(s) for |V|=%d, |E|=%d: by_length=%s",
            max_length,
            sum(summary.values()),
            num_nodes,
            num_edges,
            summary,
        )

    return cycles_by_length


def batch_chordless_cycles(
    cycles_list: Sequence[Mapping[int, Tensor]],
    edge_counts: Sequence[int],
    *,
    device: torch.device | str | None = None,
) -> dict[int, Tensor]:
    """Offset and concatenate per-graph chordless cycles for a disjoint-union batch.

    Args:
        cycles_list: Sequence of per-graph ``cycles_by_length`` dicts.
        edge_counts: Number of undirected edges ``|E_b|`` in each graph ``b``.
        device: Optional target device for batched cycle tensors.

    Returns:
        Single ``dict[int, Tensor]`` where each graph's edge indices are shifted by
        the cumulative edge offset of preceding graphs in the batch.
    """

    if len(cycles_list) != len(edge_counts):
        raise ValueError(
            f"cycles_list length ({len(cycles_list)}) must match "
            f"edge_counts length ({len(edge_counts)})"
        )

    per_length_chunks: dict[int, list[Tensor]] = {}
    edge_offset = 0
    for cycles_dict, num_edges in zip(cycles_list, edge_counts):
        for k, cycle_tensor in cycles_dict.items():
            if cycle_tensor.numel() == 0:
                continue
            shifted = cycle_tensor.to(device=device, dtype=torch.long) + edge_offset
            per_length_chunks.setdefault(k, []).append(shifted)
        edge_offset += int(num_edges)

    return {
        k: torch.cat(chunks, dim=0)
        for k, chunks in sorted(per_length_chunks.items())
    }


def _leave_one_out_product(q: Tensor) -> Tensor:
    """Compute ``prod_{j != i} q[:, j]`` for all ``i`` without division.

    Given ``q`` of shape ``(M, k)`` with ``k >= 2``, uses exclusive prefix and
    suffix products so forward values and autograd gradients remain exact and
    finite even when one or more entries of ``q`` equal ``0.0`` (i.e., ``y_hat == 1``).
    """

    num_cycles, cycle_len = q.shape
    ones = torch.ones((num_cycles, 1), dtype=q.dtype, device=q.device)

    prefix: list[Tensor] = [ones]
    for i in range(cycle_len - 1):
        prefix.append(prefix[-1] * q[:, i : i + 1])

    suffix: list[Tensor] = [ones]
    for i in range(cycle_len - 1, 0, -1):
        suffix.append(suffix[-1] * q[:, i : i + 1])
    suffix.reverse()

    return torch.cat([p * s for p, s in zip(prefix, suffix)], dim=1)


class BinaryCrossEntropyMulticutLoss(nn.Module):
    """Supervised Binary Cross Entropy loss ``L_BCE`` w.r.t. optimal solution ``y_tilde`` (pg 8).

    Since :class:`multicut_neural_network.EdgeClassifierMLP` outputs bidirectionally
    averaged cut probabilities ``y_hat = 0.5 * (p_{u,v} + p_{v,u}) in [0, 1]^|E|``,
    this module clamps ``y_hat`` to ``[eps, 1 - eps]`` before evaluating
    ``F.binary_cross_entropy`` for numerical stability under extreme logits.
    """

    def __init__(
        self,
        *,
        eps: float = DEFAULT_BCE_EPS,
        reduction: Literal["mean", "sum"] = "mean",
    ) -> None:
        super().__init__()
        if not 0.0 <= eps < 0.5:
            raise ValueError(f"eps must be in [0, 0.5), got {eps}")
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction!r}")
        self.eps = eps
        self.reduction: Literal["mean", "sum"] = reduction

    def forward(self, probabilities: Tensor, targets: Tensor) -> Tensor:
        """Compute ``L_BCE(y_hat, y_tilde)``."""

        if probabilities.ndim != 1 or targets.ndim != 1:
            raise ValueError(
                f"probabilities and targets must be 1-D tensors, got "
                f"{tuple(probabilities.shape)} and {tuple(targets.shape)}"
            )
        if probabilities.shape != targets.shape:
            raise ValueError(
                f"probabilities shape {tuple(probabilities.shape)} must match "
                f"targets shape {tuple(targets.shape)}"
            )
        if probabilities.numel() == 0:
            return probabilities.sum() * 0.0

        targets_f = targets.to(device=probabilities.device, dtype=probabilities.dtype)
        probs_safe = (
            probabilities.clamp(min=self.eps, max=1.0 - self.eps)
            if self.eps > 0.0
            else probabilities
        )
        loss = F.binary_cross_entropy(probs_safe, targets_f, reduction=self.reduction)

        if logger.isEnabledFor(logging.DEBUG):
            pos_frac = float(targets_f.detach().mean().item())
            logger.debug(
                "[BCE Loss] |E|=%d, cut_frac(y~)=%.4f, y_hat=[%s], L_BCE=%.6f",
                probabilities.shape[0],
                pos_frac,
                _tensor_stats(probabilities),
                float(loss.detach().item()),
            )

        return loss


class CycleConsistencyLoss(nn.Module):
    """Feasibility loss ``L_CCL`` from the multicut Polynomial Program (Formula 9, pgs 8-9).

    Formula (9):
        L_CCL = alpha * sum_{C in cc(G, l)} sum_{e in C}
                    y_hat_e * prod_{e' in C \\ {e}} (1 - y_hat_{e'})

    Practical runtime condition (pg 9):
        "In practice, we only consider chordless cycles of maximum length l, and
        we only consider a cycle if e is cut, hence y_hat_e >= 0.5."

    When ``only_cut_edges=True`` (default), each inner term ``(C, e)`` is multiplied
    by the detached indicator ``1[y_hat_e >= cut_threshold]`` while preserving exact
    smooth gradients through ``y_hat_e`` and every ``(1 - y_hat_{e'})`` whenever
    ``y_hat_e >= cut_threshold``. Setting ``only_cut_edges=False`` evaluates the
    exact unmasked Formula (9).

    For mini-batches of ``B`` graphs, ``reduction="mean_graph"`` (default) divides
    the batch total by ``B`` so that ``L_CCL`` stays invariant to batch size ``B``
    and balances ``L_BCE`` identically to a single graph (matching Figs. 12 & 17).
    """

    def __init__(
        self,
        alpha: float = DEFAULT_RANDOM_ALPHA,
        max_cycle_length: int = DEFAULT_RANDOM_MAX_CYCLE_LENGTH,
        *,
        only_cut_edges: bool = True,
        cut_threshold: float = DEFAULT_CUT_THRESHOLD,
        reduction: CCLReduction = "mean_graph",
    ) -> None:
        super().__init__()
        if alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        if max_cycle_length < 3:
            raise ValueError(f"max_cycle_length must be >= 3, got {max_cycle_length}")
        if not 0.0 <= cut_threshold <= 1.0:
            raise ValueError(f"cut_threshold must be in [0, 1], got {cut_threshold}")
        if reduction not in ("mean_graph", "sum"):
            raise ValueError(
                f"reduction must be 'mean_graph' or 'sum', got {reduction!r}"
            )
        self.alpha = float(alpha)
        self.max_cycle_length = int(max_cycle_length)
        self.only_cut_edges = bool(only_cut_edges)
        self.cut_threshold = float(cut_threshold)
        self.reduction: CCLReduction = reduction

    def forward(
        self,
        probabilities: Tensor,
        cycles_by_length: Mapping[int, Tensor] | None = None,
        *,
        num_nodes: int | None = None,
        undirected_edges: Tensor | None = None,
        num_graphs: int = 1,
        alpha: float | None = None,
        compute_when_zero_alpha: bool = False,
    ) -> CCLResult:
        """Evaluate Formula (9) on ``probabilities`` (``y_hat in [0, 1]^|E|``).

        Caller may pass either precomputed ``cycles_by_length`` (fast path) or
        ``(num_nodes, undirected_edges)`` to extract ``cc(G, l)`` on demand.
        """

        if probabilities.ndim != 1:
            raise ValueError(
                f"probabilities must be 1-D of shape (|E|,), got {tuple(probabilities.shape)}"
            )
        if num_graphs <= 0:
            raise ValueError(f"num_graphs must be positive, got {num_graphs}")

        eff_alpha = self.alpha if alpha is None else float(alpha)
        if eff_alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {eff_alpha}")

        zero_scalar = probabilities.sum() * 0.0

        # Skip cycle work entirely during BCE-only warmup unless raw CCL logging is requested.
        if eff_alpha == 0.0 and not compute_when_zero_alpha:
            return CCLResult(
                loss=zero_scalar,
                raw_ccl=0.0,
                alpha=0.0,
                active_terms=0,
                total_cycles=0,
                per_length_raw={},
            )

        if cycles_by_length is None:
            if num_nodes is None or undirected_edges is None:
                raise ValueError(
                    "Either cycles_by_length or both (num_nodes, undirected_edges) "
                    "must be provided to CycleConsistencyLoss."
                )
            cycles_by_length = extract_chordless_cycles(
                num_nodes,
                undirected_edges,
                self.max_cycle_length,
                device=probabilities.device,
            )

        raw_total = zero_scalar
        active_terms = 0
        total_cycles = 0
        per_length_raw: dict[int, float] = {}
        denom = float(num_graphs) if self.reduction == "mean_graph" else 1.0

        for cycle_len, cycle_edges in sorted(cycles_by_length.items()):
            if cycle_len < 3 or cycle_len > self.max_cycle_length:
                continue
            if cycle_edges.numel() == 0:
                continue
            if cycle_edges.ndim != 2 or cycle_edges.shape[1] != cycle_len:
                raise ValueError(
                    f"cycles_by_length[{cycle_len}] must have shape (M, {cycle_len}), "
                    f"got {tuple(cycle_edges.shape)}"
                )

            idx = cycle_edges.to(device=probabilities.device, dtype=torch.long)
            p = probabilities[idx]  # (M_k, k)
            total_cycles += int(p.shape[0])

            if self.only_cut_edges:
                cut_mask = p.detach() >= self.cut_threshold
                # Fast skip for cycles with no cut edge at all.
                any_cut = cut_mask.any(dim=1)
                if not bool(any_cut.any().item()):
                    per_length_raw[cycle_len] = 0.0
                    continue
                p_active = p[any_cut]
                mask_active = cut_mask[any_cut]
                loo_prod = _leave_one_out_product(1.0 - p_active)
                terms = p_active * loo_prod * mask_active.to(p_active.dtype)
                active_terms += int(mask_active.sum().item())
            else:
                loo_prod = _leave_one_out_product(1.0 - p)
                terms = p * loo_prod
                active_terms += int(terms.numel())

            length_sum = terms.sum()
            raw_total = raw_total + length_sum
            per_length_raw[cycle_len] = float(length_sum.detach().item()) / denom

        raw_reduced = raw_total / denom
        loss = eff_alpha * raw_reduced
        raw_ccl_float = float(raw_reduced.detach().item())

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[Formula 9 | CCL] alpha=%.5f, l=%d, only_cut=%s, graphs=%d, "
                "cycles=%d, active_terms=%d, raw_ccl=%.6f, L_CCL=%.6f, by_len=%s",
                eff_alpha,
                self.max_cycle_length,
                self.only_cut_edges,
                num_graphs,
                total_cycles,
                active_terms,
                raw_ccl_float,
                float(loss.detach().item()),
                {k: round(v, 5) for k, v in per_length_raw.items()},
            )

        return CCLResult(
            loss=loss,
            raw_ccl=raw_ccl_float,
            alpha=eff_alpha,
            active_terms=active_terms,
            total_cycles=total_cycles,
            per_length_raw=per_length_raw,
        )


class MulticutLoss(nn.Module):
    """Combined Section 3.1 Multicut training loss ``L = L_BCE + L_CCL`` (pg 9)."""

    def __init__(
        self,
        alpha: float = DEFAULT_RANDOM_ALPHA,
        max_cycle_length: int = DEFAULT_RANDOM_MAX_CYCLE_LENGTH,
        *,
        only_cut_edges: bool = True,
        cut_threshold: float = DEFAULT_CUT_THRESHOLD,
        bce_eps: float = DEFAULT_BCE_EPS,
        ccl_reduction: CCLReduction = "mean_graph",
    ) -> None:
        super().__init__()
        self.bce = BinaryCrossEntropyMulticutLoss(eps=bce_eps, reduction="mean")
        self.ccl = CycleConsistencyLoss(
            alpha=alpha,
            max_cycle_length=max_cycle_length,
            only_cut_edges=only_cut_edges,
            cut_threshold=cut_threshold,
            reduction=ccl_reduction,
        )

    @property
    def alpha(self) -> float:
        return self.ccl.alpha

    @alpha.setter
    def alpha(self, value: float) -> None:
        if value < 0.0:
            raise ValueError(f"alpha must be non-negative, got {value}")
        self.ccl.alpha = float(value)

    @property
    def max_cycle_length(self) -> int:
        return self.ccl.max_cycle_length

    def forward(
        self,
        probabilities: Tensor,
        targets: Tensor,
        cycles_by_length: Mapping[int, Tensor] | None = None,
        *,
        num_nodes: int | None = None,
        undirected_edges: Tensor | None = None,
        num_graphs: int = 1,
        alpha: float | None = None,
        compute_raw_ccl_when_zero: bool = False,
    ) -> LossBreakdown:
        """Compute total loss ``L = L_BCE + L_CCL`` and component diagnostics."""

        bce_loss = self.bce(probabilities, targets)
        ccl_res = self.ccl(
            probabilities,
            cycles_by_length=cycles_by_length,
            num_nodes=num_nodes,
            undirected_edges=undirected_edges,
            num_graphs=num_graphs,
            alpha=alpha,
            compute_when_zero_alpha=compute_raw_ccl_when_zero,
        )
        total_loss = bce_loss + ccl_res.loss

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[Multicut Loss] L=%.6f = L_BCE(%.6f) + L_CCL(%.6f) "
                "[alpha=%.5f, raw_ccl=%.6f]",
                float(total_loss.detach().item()),
                float(bce_loss.detach().item()),
                float(ccl_res.loss.detach().item()),
                ccl_res.alpha,
                ccl_res.raw_ccl,
            )

        return LossBreakdown(
            total_loss=total_loss,
            bce_loss=bce_loss,
            ccl_loss=ccl_res.loss,
            raw_ccl=ccl_res.raw_ccl,
            alpha=ccl_res.alpha,
            active_cycle_terms=ccl_res.active_terms,
            total_cycles=ccl_res.total_cycles,
        )


@dataclass(frozen=True)
class AlphaSchedule:
    """Piecewise linear schedule for CCL weight ``alpha`` (Fig. 6 & Appendix H, pg 31).

    In Appendix H (RandomMP training settings):
        - ``0 <= instances_seen < 3_000_000``: ``alpha = 0`` (pure BCE phase)
        - ``3_000_000 <= instances_seen < 3_100_000``: linear ramp ``0 -> 0.01``
        - ``instances_seen >= 3_100_000``: constant ``alpha = 0.01``

    Setting ``start_instances=0, ramp_instances=0`` yields a constant ``target_alpha``
    from the very first step. Setting ``target_alpha=0.0`` disables CCL throughout.
    """

    target_alpha: float
    start_instances: int = 0
    ramp_instances: int = 0

    def __post_init__(self) -> None:
        if self.target_alpha < 0.0:
            raise ValueError(f"target_alpha must be non-negative, got {self.target_alpha}")
        if self.start_instances < 0:
            raise ValueError(
                f"start_instances must be non-negative, got {self.start_instances}"
            )
        if self.ramp_instances < 0:
            raise ValueError(
                f"ramp_instances must be non-negative, got {self.ramp_instances}"
            )

    def value_at(self, instances_seen: int) -> float:
        """Return ``alpha`` after observing ``instances_seen`` training graphs."""

        if instances_seen < 0:
            raise ValueError(f"instances_seen must be non-negative, got {instances_seen}")
        if self.target_alpha == 0.0:
            return 0.0
        if instances_seen < self.start_instances:
            return 0.0
        if self.ramp_instances == 0:
            return self.target_alpha
        progress = (instances_seen - self.start_instances) / float(self.ramp_instances)
        alpha = self.target_alpha * min(1.0, max(0.0, progress))
        logger.debug(
            "[Alpha Schedule] instances_seen=%d -> alpha=%.6f (target=%.6f, start=%d, ramp=%d)",
            instances_seen,
            alpha,
            self.target_alpha,
            self.start_instances,
            self.ramp_instances,
        )
        return alpha

    def is_ccl_active(self, instances_seen: int) -> bool:
        """Return True iff ``value_at(instances_seen) > 0``."""

        return self.value_at(instances_seen) > 0.0
