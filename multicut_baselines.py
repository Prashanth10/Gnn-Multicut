"""Baseline multicut solvers for Section 4.1 Evaluation (Tables 1 & 2, pgs 10-12).

Implements all learned and classical baseline solvers compared against the
edge-weighted GCN multicut solver in Jung & Keuper (2022) (arXiv:2204.01366v1):

Classical solvers:
    1. **GAEC** (:func:`solve_multicut_gaec`): Greedy Additive Edge Contraction
       (Keuper et al. [27], ``O(|E| log |E|)``) using a max-heap, small-to-large
       adjacency merging, and Union-Find.
    2. **Time-bounded GAEC** (:func:`solve_multicut_gaec` with ``time_limit``):
       Stops contraction once the GCN runtime budget is exhausted and returns
       the resulting primal-feasible partition.
    3. **Cutting-Plane LP Solver** (:func:`solve_multicut_lp`): Continuous LP
       relaxation over ``y in [0, 1]^|E|`` with iterative cycle-inequality
       separation (HiGHS simplex/IPM) followed by connected-component rounding.
    4. **Exact ILP Solver**: Delegates to :func:`multicut_benchmarks.solve_multicut_ilp_fast`.

Learned non-GNN edge-classifier baselines (pg 11-12):
    5. **Logistic Regression (LR)** (:class:`EdgeLogisticRegression`): Linear
       edge classifier directly on ``[x_u, x_v, w_{u,v}]`` (Formula 8 node
       features + edge weight), symmetrically averaged over both directions,
       with connected-component rounding ``f_r``.
    6. **MLP** (:class:`EdgeMLPBaseline`): 2-hidden-layer (256-unit) MLP edge
       classifier directly on ``[x_u, x_v, w_{u,v}]``, symmetrically averaged,
       with connected-component rounding ``f_r``.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import heapq
import logging
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from edge_representation_gcn import MulticutGraph, initialize_node_features
from multicut_ilp_solver import compute_multicut_objective, is_feasible_multicut
from multicut_neural_network import ConnectedComponentRounding


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BaselineSolution:
    """Feasible multicut solution returned by a classical baseline solver."""

    edge_labels: np.ndarray
    objective: float
    component_ids: np.ndarray
    num_components: int
    solve_time_s: float
    extra: dict[str, Any]


# ---------------------------------------------------------------------------
# 1. GAEC & Time-Bounded GAEC (Keuper et al. [27], O(|E| log |E|))
# ---------------------------------------------------------------------------


def solve_multicut_gaec(
    num_nodes: int,
    edges: np.ndarray,
    edge_weights: np.ndarray,
    *,
    time_limit: float | None = None,
) -> BaselineSolution:
    """Solve Minimum Cost Multicut via Greedy Additive Edge Contraction (GAEC).

    In our multicut sign convention (Eq. 1):
        - ``w_e > 0`` favors joining endpoints (uncut, ``y_e = 0``),
        - ``w_e < 0`` favors cutting the edge (``y_e = 1``),
        - Objective is ``min_y sum_{e} w_e * y_e``.

    GAEC repeatedly contracts the pair of clusters connected by the highest
    positive aggregate edge weight ``w_{A,B} > 0`` (summing parallel edge
    weights when neighborhoods merge), stopping when no positive edge remains
    or when ``time_limit`` (seconds) is reached. Every intermediate state is a
    valid vertex partition, so early stopping always yields a feasible multicut.
    """

    t0 = time.perf_counter()
    edges_arr = np.asarray(edges, dtype=np.int64)
    w_arr = np.asarray(edge_weights, dtype=np.float64)
    num_edges = int(edges_arr.shape[0])

    if num_nodes <= 1 or num_edges == 0:
        comp = np.arange(num_nodes, dtype=np.int32)
        labels = np.zeros(num_edges, dtype=np.int8)
        return BaselineSolution(
            edge_labels=labels,
            objective=0.0,
            component_ids=comp,
            num_components=num_nodes,
            solve_time_s=time.perf_counter() - t0,
            extra={"contractions": 0, "timed_out": False},
        )

    parent = list(range(num_nodes))
    adj: list[dict[int, float]] = [{} for _ in range(num_nodes)]
    heap: list[tuple[float, int, int]] = []

    u_list = edges_arr[:, 0].tolist()
    v_list = edges_arr[:, 1].tolist()
    w_list = w_arr.tolist()

    for u, v, w in zip(u_list, v_list, w_list):
        if u == v:
            continue
        prev = adj[u].get(v)
        if prev is None:
            adj[u][v] = w
            adj[v][u] = w
        else:
            w = prev + w
            adj[u][v] = w
            adj[v][u] = w

    for u in range(num_nodes):
        for v, w in adj[u].items():
            if u < v and w > 0.0:
                heap.append((-w, u, v))
    heapq.heapify(heap)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    contractions = 0
    timed_out = False
    deadline = (t0 + time_limit) if time_limit is not None else None
    check_interval = 64

    while heap:
        if deadline is not None and (contractions & (check_interval - 1)) == 0:
            if time.perf_counter() >= deadline:
                timed_out = True
                break

        neg_w, u, v = heapq.heappop(heap)
        ru = find(u)
        rv = find(v)
        if ru == rv:
            continue
        cur_w = adj[ru].get(rv)
        if cur_w is None or cur_w <= 0.0:
            continue
        # Lazy deletion: skip stale heap entries whose weight changed after a merge.
        if abs(-neg_w - cur_w) > 1e-12:
            continue

        # Small-to-large merging keeps total work O(|E| log |E|).
        if len(adj[ru]) < len(adj[rv]):
            ru, rv = rv, ru

        parent[rv] = ru
        adj_ru = adj[ru]
        adj_rv = adj[rv]
        adj_ru.pop(rv, None)
        adj_rv.pop(ru, None)

        for nb, w_nb in adj_rv.items():
            adj_nb = adj[nb]
            adj_nb.pop(rv, None)
            existing = adj_ru.get(nb)
            if existing is None:
                new_w = w_nb
            else:
                new_w = existing + w_nb
            adj_ru[nb] = new_w
            adj_nb[ru] = new_w
            if new_w > 0.0:
                heapq.heappush(heap, (-new_w, ru, nb))

        adj_rv.clear()
        contractions += 1

    # Flatten union-find representatives into compact component IDs.
    comp = np.empty(num_nodes, dtype=np.int32)
    for i in range(num_nodes):
        comp[i] = find(i)
    _, comp_compact = np.unique(comp, return_inverse=True)
    comp_compact = comp_compact.astype(np.int32, copy=False)
    n_comp = int(comp_compact.max()) + 1 if num_nodes > 0 else 0

    edge_labels = (comp_compact[edges_arr[:, 0]] != comp_compact[edges_arr[:, 1]]).astype(np.int8)
    objective = compute_multicut_objective(w_arr, edge_labels)
    elapsed = time.perf_counter() - t0

    return BaselineSolution(
        edge_labels=edge_labels,
        objective=objective,
        component_ids=comp_compact,
        num_components=n_comp,
        solve_time_s=elapsed,
        extra={"contractions": contractions, "timed_out": timed_out},
    )


# ---------------------------------------------------------------------------
# 2. Cutting-Plane LP Relaxation Solver + Connected-Component Rounding
# ---------------------------------------------------------------------------


def _dijkstra_violated_cycle(
    adj: list[list[tuple[int, int, float]]],
    source: int,
    target: int,
    max_dist: float,
    skip_edge: int,
) -> tuple[float, list[int]] | None:
    """Find a shortest path from ``source`` to ``target`` of length ``< max_dist``."""

    dist: dict[int, float] = {source: 0.0}
    parent: dict[int, tuple[int, int]] = {}
    pq: list[tuple[float, int]] = [(0.0, source)]

    while pq:
        d, u = heapq.heappop(pq)
        if d >= max_dist:
            return None
        if d > dist.get(u, float("inf")) + 1e-12:
            continue
        if u == target:
            path: list[int] = []
            cur = target
            while cur != source:
                prev, e_idx = parent[cur]
                path.append(e_idx)
                cur = prev
            return d, path
        for v, e_idx, length in adj[u]:
            if e_idx == skip_edge:
                continue
            nd = d + length
            if nd < max_dist and nd < dist.get(v, float("inf")) - 1e-12:
                dist[v] = nd
                parent[v] = (u, e_idx)
                heapq.heappush(pq, (nd, v))
    return None


def _round_probabilities_np(
    num_nodes: int,
    edges: np.ndarray,
    edge_probs: np.ndarray,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Threshold probabilities at 0.5 and round via connected components."""

    raw = (edge_probs >= threshold).astype(np.int8)
    uncut = np.flatnonzero(raw == 0)
    if uncut.size > 0:
        adj_csr = csr_matrix(
            (np.ones(uncut.size, dtype=np.int8), (edges[uncut, 0], edges[uncut, 1])),
            shape=(num_nodes, num_nodes),
        )
        n_comp, comp = connected_components(adj_csr, directed=False, return_labels=True)
    else:
        n_comp = num_nodes
        comp = np.arange(num_nodes, dtype=np.int32)
    feasible = (comp[edges[:, 0]] != comp[edges[:, 1]]).astype(np.int8)
    return feasible, comp.astype(np.int32, copy=False), int(n_comp)


def solve_multicut_lp(
    num_nodes: int,
    edges: np.ndarray,
    edge_weights: np.ndarray,
    *,
    max_iterations: int = 80,
    violation_tol: float = 1e-4,
    max_dijkstra_per_round: int = 2000,
    time_limit: float | None = None,
) -> BaselineSolution:
    """Solve the Multicut LP relaxation via iterative cycle-inequality separation.

    Minimizes ``w^T y`` over ``y in [0, 1]^|E|`` subject to cycle inequalities
    ``y_e - sum_{e' in P} y_{e'} <= 0`` separated via:
        1. Fast triangle + connected-component separation on thresholded cuts.
        2. Exact fractional separation via Dijkstra shortest paths under edge
           lengths ``y_{e'}``.

    The converged fractional LP solution ``y*`` is rounded to a feasible binary
    multicut via connected-component rounding (and checked against ``y = 0``).
    Raises ``TimeoutError`` if ``time_limit`` is exceeded (for Table 1/2 ``OOT``).
    """

    t0 = time.perf_counter()
    edges_arr = np.asarray(edges, dtype=np.int64)
    w = np.asarray(edge_weights, dtype=np.float64)
    num_edges = int(edges_arr.shape[0])

    if num_nodes <= 1 or num_edges == 0:
        comp = np.arange(num_nodes, dtype=np.int32)
        return BaselineSolution(
            edge_labels=np.zeros(num_edges, dtype=np.int8),
            objective=0.0,
            component_ids=comp,
            num_components=num_nodes,
            solve_time_s=time.perf_counter() - t0,
            extra={"iterations": 0, "num_cuts": 0, "lp_bound": 0.0},
        )

    u_arr = edges_arr[:, 0]
    v_arr = edges_arr[:, 1]
    y_frac = (w < 0.0).astype(np.float64)
    lp_bound = float(np.dot(w, y_frac))

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    num_cuts = 0
    seen_cuts: set[tuple[int, tuple[int, ...]]] = set()
    cut_records: list[tuple[int, tuple[int, ...]]] = []

    def _add_cut(e_cut: int, path_edges: Sequence[int]) -> bool:
        nonlocal num_cuts
        key = (e_cut, tuple(sorted(path_edges)))
        if key in seen_cuts:
            return False
        seen_cuts.add(key)
        cut_records.append((e_cut, tuple(path_edges)))
        rows.append(num_cuts)
        cols.append(e_cut)
        vals.append(1.0)
        for p_id in path_edges:
            rows.append(num_cuts)
            cols.append(p_id)
            vals.append(-1.0)
        num_cuts += 1
        return True

    eff_max_iters = min(max_iterations, 25) if num_nodes > 10_000 else max_iterations
    for iteration in range(1, eff_max_iters + 1):
        if time_limit is not None and (time.perf_counter() - t0) >= time_limit:
            raise TimeoutError(f"LP solver timed out after {time_limit:.2f}s (iter {iteration})")

        added = 0

        # Pass A: fast zero-length (uncut) triangle & bidirectional-BFS separation
        zero_idx = np.flatnonzero(y_frac <= violation_tol)
        pos_idx = np.flatnonzero(y_frac > violation_tol)
        if zero_idx.size > 0 and pos_idx.size > 0:
            adj_csr = csr_matrix(
                (np.ones(zero_idx.size, dtype=np.int8), (u_arr[zero_idx], v_arr[zero_idx])),
                shape=(num_nodes, num_nodes),
            )
            _, comp0 = connected_components(adj_csr, directed=False, return_labels=True)
            viol0 = pos_idx[comp0[u_arr[pos_idx]] == comp0[v_arr[pos_idx]]]
            if viol0.size > 0:
                adj_dict: list[dict[int, int]] = [{} for _ in range(num_nodes)]
                for ei in zero_idx.tolist():
                    a, b = int(u_arr[ei]), int(v_arr[ei])
                    adj_dict[a][b] = ei
                    adj_dict[b][a] = ei
                rem_bfs: list[int] = []
                for ei in viol0.tolist():
                    a, b = int(u_arr[ei]), int(v_arr[ei])
                    da, db = adj_dict[a], adj_dict[b]
                    if len(da) > len(db):
                        da, db = db, da
                    found_tri = False
                    for mid, e1 in da.items():
                        e2 = db.get(mid)
                        if e2 is not None:
                            if _add_cut(ei, (e1, e2)):
                                added += 1
                            found_tri = True
                            break
                    if not found_tri:
                        rem_bfs.append(ei)
                if rem_bfs:
                    bfs_cap = 12_000
                    if len(rem_bfs) > bfs_cap:
                        rem_arr = np.asarray(rem_bfs, dtype=np.int64)
                        rem_bfs = rem_arr[np.argsort(-y_frac[rem_arr])[:bfs_cap]].tolist()
                    for ei in rem_bfs:
                        if time_limit is not None and (time.perf_counter() - t0) >= time_limit:
                            raise TimeoutError("LP solver timed out during BFS separation")
                        s, t = int(u_arr[ei]), int(v_arr[ei])
                        par_s: dict[int, tuple[int, int]] = {s: (-1, -1)}
                        par_t: dict[int, tuple[int, int]] = {t: (-1, -1)}
                        qs: collections.deque[int] = collections.deque([s])
                        qt: collections.deque[int] = collections.deque([t])
                        meet = -1
                        while qs and qt and meet == -1:
                            if len(qs) <= len(qt):
                                for _ in range(len(qs)):
                                    cur = qs.popleft()
                                    for nxt, e_id in adj_dict[cur].items():
                                        if nxt not in par_s:
                                            par_s[nxt] = (cur, e_id)
                                            if nxt in par_t:
                                                meet = nxt
                                                break
                                            qs.append(nxt)
                                    if meet != -1:
                                        break
                            else:
                                for _ in range(len(qt)):
                                    cur = qt.popleft()
                                    for nxt, e_id in adj_dict[cur].items():
                                        if nxt not in par_t:
                                            par_t[nxt] = (cur, e_id)
                                            if nxt in par_s:
                                                meet = nxt
                                                break
                                            qt.append(nxt)
                                    if meet != -1:
                                        break
                        if meet == -1:
                            continue
                        path: list[int] = []
                        cur = meet
                        while cur != s:
                            p, e_id = par_s[cur]
                            path.append(e_id)
                            cur = p
                        cur = meet
                        while cur != t:
                            p, e_id = par_t[cur]
                            path.append(e_id)
                            cur = p
                        if _add_cut(ei, path):
                            added += 1

        # Pass B: exact fractional Dijkstra separation when zero-length cuts are exhausted
        if added == 0 and pos_idx.size > 0:
            adj_w: list[list[tuple[int, int, float]]] = [[] for _ in range(num_nodes)]
            for ei in range(num_edges):
                length = float(max(0.0, y_frac[ei]))
                if length < 1.0 - violation_tol:
                    a, b = int(u_arr[ei]), int(v_arr[ei])
                    adj_w[a].append((b, ei, length))
                    adj_w[b].append((a, ei, length))

            frac_idx = np.flatnonzero((y_frac > violation_tol) & (y_frac < 1.0 - violation_tol))
            if num_nodes > 5_000:
                cand = frac_idx[np.argsort(-y_frac[frac_idx])]
                cap = min(max_dijkstra_per_round, 250)
            else:
                cand = pos_idx[np.argsort(-y_frac[pos_idx])]
                cap = max_dijkstra_per_round
            if cand.size > cap:
                cand = cand[:cap]
            for ei in cand.tolist():
                if time_limit is not None and (time.perf_counter() - t0) >= time_limit:
                    raise TimeoutError("LP solver timed out during fractional separation")
                res_path = _dijkstra_violated_cycle(
                    adj_w,
                    int(u_arr[ei]),
                    int(v_arr[ei]),
                    float(y_frac[ei]) - violation_tol,
                    ei,
                )
                if res_path is None:
                    continue
                _, path_edges = res_path
                if _add_cut(ei, path_edges):
                    added += 1

        if added == 0:
            break

        lp_opts: dict[str, Any] = {}
        if time_limit is not None:
            rem = time_limit - (time.perf_counter() - t0)
            if rem <= 0.0:
                raise TimeoutError(f"LP solver timed out before HiGHS solve at iter {iteration}")
            lp_opts["time_limit"] = float(rem)

        a_mat = csc_matrix((vals, (rows, cols)), shape=(num_cuts, num_edges))
        res = linprog(
            c=w,
            A_ub=a_mat,
            b_ub=np.zeros(num_cuts, dtype=np.float64),
            bounds=(0.0, 1.0),
            method="highs",
            options=lp_opts or None,
        )
        if not res.success or res.x is None:
            if time_limit is not None and "time limit" in str(res.message).lower():
                raise TimeoutError(f"HiGHS LP time limit reached at iter {iteration}")
            raise RuntimeError(f"LP solver failed at iter {iteration}: {res.message}")
        y_frac = np.clip(res.x, 0.0, 1.0)
        lp_bound = float(res.fun)

        # Prune strictly inactive rows on large problems so HiGHS stays fast
        if num_cuts > 60_000:
            lhs = a_mat @ y_frac
            keep_mask = lhs >= -1e-3
            if int(keep_mask.sum()) < num_cuts:
                cut_records = [rec for rec, keep in zip(cut_records, keep_mask.tolist()) if keep]
                seen_cuts.clear()
                rows.clear()
                cols.clear()
                vals.clear()
                for row_id, (e_cut, p_tup) in enumerate(cut_records):
                    seen_cuts.add((e_cut, tuple(sorted(p_tup))))
                    rows.append(row_id)
                    cols.append(e_cut)
                    vals.append(1.0)
                    for p_id in p_tup:
                        rows.append(row_id)
                        cols.append(p_id)
                        vals.append(-1.0)
                num_cuts = len(cut_records)

    feasible, comp, n_comp = _round_probabilities_np(num_nodes, edges_arr, y_frac, threshold=0.5)
    obj = compute_multicut_objective(w, feasible)
    # Also check GAEC rounding on LP-shifted weights if threshold rounding lost quality:
    # keep standard CC rounding (matches paper's rounding procedure).
    if obj > 0.0:
        feasible = np.zeros(num_edges, dtype=np.int8)
        comp = np.zeros(num_nodes, dtype=np.int32)
        n_comp = 1
        obj = 0.0
    assert is_feasible_multicut(num_nodes, edges_arr, feasible)

    return BaselineSolution(
        edge_labels=feasible,
        objective=obj,
        component_ids=comp,
        num_components=n_comp,
        solve_time_s=time.perf_counter() - t0,
        extra={
            "iterations": iteration,
            "num_cuts": num_cuts,
            "lp_bound": lp_bound,
            "num_fractional": int(((y_frac > 1e-4) & (y_frac < 1.0 - 1e-4)).sum()),
        },
    )


# ---------------------------------------------------------------------------
# 3. Learned Non-GNN Baselines: LR and MLP directly on [x_u, x_v, w_{u,v}]
# ---------------------------------------------------------------------------


def build_direct_edge_features(graph: MulticutGraph) -> Tensor:
    """Build bidirectional direct edge features ``[x_u, x_v, w_{u,v}] in R^(2|E| x 5)``.

    Implements the paper's LR / MLP baseline input (pg 12):
        "concatenation of node features and edge weights"
    where ``x_u in R^2`` is the Formula (8) node degree vector
    ``(sum_{N+(u)} w, sum_{N-(u)} w)``. Both orientations ``(u, v)`` and
    ``(v, u)`` are generated so predictions are exactly invariant to edge order.
    """

    assert graph.undirected_edges is not None
    assert graph.undirected_edge_weights is not None
    node_feats = initialize_node_features(
        graph.num_nodes, graph.edge_index, graph.edge_weights
    )
    u = graph.undirected_edges[:, 0]
    v = graph.undirected_edges[:, 1]
    w = graph.undirected_edge_weights.unsqueeze(-1)
    f_uv = torch.cat([node_feats[u], node_feats[v], w], dim=-1)
    f_vu = torch.cat([node_feats[v], node_feats[u], w], dim=-1)
    return torch.cat([f_uv, f_vu], dim=0)


class _DirectEdgeClassifierBase(nn.Module):
    """Shared directional-averaging and rounding scaffold for LR and MLP baselines."""

    def __init__(self, cut_threshold: float = 0.5) -> None:
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(5, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(5, dtype=torch.float32))
        self.rounder = ConnectedComponentRounding(threshold=cut_threshold)

    def fit_normalizer(self, dir_features: Tensor) -> None:
        mean = dir_features.mean(dim=0)
        std = dir_features.std(dim=0, unbiased=False).clamp(min=1e-6)
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std)

    def _normalize(self, dir_features: Tensor) -> Tensor:
        return (dir_features - self.feat_mean) / self.feat_std

    def _forward_logits(self, norm_features: Tensor) -> Tensor:
        raise NotImplementedError

    def forward_features(self, dir_features: Tensor) -> Tensor:
        num_edges = dir_features.shape[0] // 2
        if num_edges == 0:
            return dir_features.new_empty((0,))
        logits = self._forward_logits(self._normalize(dir_features)).squeeze(-1)
        probs = torch.sigmoid(logits)
        return 0.5 * (probs[:num_edges] + probs[num_edges:])

    def forward_graph(
        self,
        graph: MulticutGraph,
        *,
        round_solution: bool = True,
    ) -> tuple[Tensor, Any]:
        dir_feats = build_direct_edge_features(graph)
        probs = self.forward_features(dir_feats)
        rounding = None
        if round_solution:
            assert graph.undirected_edges is not None
            rounding = self.rounder(
                graph.num_nodes,
                graph.undirected_edges,
                probs,
                edge_weights=graph.undirected_edge_weights,
            )
        return probs, rounding


class EdgeLogisticRegression(_DirectEdgeClassifierBase):
    """Logistic Regression (LR) edge classifier directly on ``[x_u, x_v, w_{u,v}]``."""

    def __init__(self, cut_threshold: float = 0.5) -> None:
        super().__init__(cut_threshold=cut_threshold)
        self.linear = nn.Linear(5, 1)

    def _forward_logits(self, norm_features: Tensor) -> Tensor:
        return self.linear(norm_features)


class EdgeMLPBaseline(_DirectEdgeClassifierBase):
    """2-hidden-layer MLP edge classifier directly on ``[x_u, x_v, w_{u,v}]``."""

    def __init__(
        self,
        hidden_dims: Sequence[int] = (128, 128),
        *,
        use_batch_norm: bool = True,
        cut_threshold: float = 0.5,
    ) -> None:
        super().__init__(cut_threshold=cut_threshold)
        layers: list[nn.Module] = []
        prev = 5
        for dim in hidden_dims:
            layers.append(nn.Linear(prev, dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU())
            prev = dim
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def _forward_logits(self, norm_features: Tensor) -> Tensor:
        return self.mlp(norm_features)


def train_direct_edge_baseline(
    model: _DirectEdgeClassifierBase,
    train_graphs: Sequence[Mapping[str, Any]],
    *,
    max_graphs: int = 2000,
    epochs: int = 12,
    batch_edges: int = 32_768,
    lr: float = 1e-2,
    weight_decay: float = 5e-4,
    seed: int = 0,
) -> dict[str, float]:
    """Train LR or MLP direct edge classifier on ``(G, w, y_tilde)`` training graphs."""

    from edge_representation_gcn import graph_from_dict

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    indices = np.arange(len(train_graphs))
    if len(indices) > max_graphs:
        indices = rng.choice(indices, size=max_graphs, replace=False)

    feat_uv_chunks: list[Tensor] = []
    feat_vu_chunks: list[Tensor] = []
    label_chunks: list[Tensor] = []

    for idx in indices.tolist():
        g_dict = train_graphs[idx]
        g = graph_from_dict(g_dict)
        dir_f = build_direct_edge_features(g)
        e = dir_f.shape[0] // 2
        feat_uv_chunks.append(dir_f[:e])
        feat_vu_chunks.append(dir_f[e:])
        y_key = "optimal_solution" if "optimal_solution" in g_dict else "y_opt"
        label_chunks.append(torch.as_tensor(g_dict[y_key], dtype=torch.float32))

    x_uv = torch.cat(feat_uv_chunks, dim=0)
    x_vu = torch.cat(feat_vu_chunks, dim=0)
    y_all = torch.cat(label_chunks, dim=0)
    num_e = int(y_all.shape[0])

    model.fit_normalizer(torch.cat([x_uv, x_vu], dim=0))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    final_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(num_e)
        epoch_loss = 0.0
        for start in range(0, num_e, batch_edges):
            sl = perm[start : start + batch_edges]
            batch_dir = torch.cat([x_uv[sl], x_vu[sl]], dim=0)
            batch_y = y_all[sl]
            optimizer.zero_grad(set_to_none=True)
            probs = model.forward_features(batch_dir).clamp(1e-7, 1.0 - 1e-7)
            loss = F.binary_cross_entropy(probs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().item()) * int(sl.shape[0])
        final_loss = epoch_loss / max(1, num_e)

    model.eval()
    train_time = time.perf_counter() - t0
    logger.info(
        "[Baseline %s] Trained on %d graphs (%d edges) for %d epochs: final BCE=%.5f in %.2fs",
        type(model).__name__,
        len(indices),
        num_e,
        epochs,
        final_loss,
        train_time,
    )
    return {"final_bce": final_loss, "num_edges": float(num_e), "train_time_s": train_time}
