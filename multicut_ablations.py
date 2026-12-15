"""Section 4.2 Ablation Studies & Paper Figure Generation (pgs 12-15, Figs. 1, 5, 6, 13).

Implements all ablation studies and visual analyses from pages 12-15 (stopping
before Section 5 Conclusion) of Jung & Keuper (2022):
    "Learning to solve Minimum Cost Multicuts efficiently using Edge-Weighted
    Graph Convolutional Neural Networks" (arXiv:2204.01366v1).

Implemented components:
    1. **Edge-Weighted GCN Ablation (Table 3 & Fig. 5a-b, pgs 12-14)**:
       Trains and evaluates GCN variants on IrisMP without CCL (``alpha = 0``):
         - ``- Laplacian`` (``GCN`` in Fig. 5a-b)
         - ``+ edge weights``
         - ``+ signed norm. (= GCN_W)``
         - ``- edge weights``
         - ``GCN_W_BN`` (for Fig. 5a-b training/eval BCE curves)
       Evaluates all trained variants across the Section 4.1 test datasets and
       formats Table 3 alongside Paper Table 3.
    2. **Network Depth Ablation (Fig. 5c, pgs 13-14)**:
       Trains ``GCN_W_BN`` on IrisMP across varying depths
       ``[1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40]`` and evaluates optimal
       objective ratio on IrisMP, RandomMP, and BSDS300.
    3. **Cycle Consistency Loss Ablation (Fig. 6a-c, pgs 13-14)**:
       Compares ``No CCL`` vs. ``CCL`` by continuing from the 3M-instance
       RandomMP checkpoint (``checkpoints/randommp/last_checkpoint.pt``) as well
       as running a matched IrisMP comparison, recording pre-rounding
       feasibility ratio, exact optimal solution ratio, and optimal objective
       ratio.
    4. **Meaningful Embeddings (Fig. 1, pg 2 & Fig. 13, pg 27; Section 4.2 pg 14-15)**:
       Visualizes the learned 128-D node embeddings of the best trained
       ``GCN_W_BN`` model on IrisMP test graphs:
         - Graph cut & node clustering (model vs. optimal ILP)
         - Ordered pairwise cosine similarity heatmap (``[-1, 1]``)
         - 2D PCA projection (``PC1`` vs ``PC2``) colored by model cluster.
    5. **Section 4.1 Comparison Figures**:
       Generates bar charts and log-log scaling plots comparing our Section 4.1
       Tables 1 & 2 results directly against Paper Tables 1 & 2.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

# Configure headless Matplotlib cache directory before importing matplotlib.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
import torch

from edge_representation_gcn import graph_from_dict
from multicut_benchmarks import (
    PAPER_TABLE1_RESULTS,
    PAPER_TABLE2_RESULTS,
    PAPER_TABLE3_RESULTS,
    TEST_DATASET_ORDER,
    load_all_test_benchmarks,
    load_npz_graph_dicts,
)
from multicut_evaluation import (
    configure_cpu_threads,
    evaluate_gnn_on_dataset,
    load_trained_multicut_model,
)
from multicut_ilp_solver import compute_multicut_objective, compute_optimal_objective_ratio
from multicut_neural_network import MulticutNeuralNetwork
from multicut_training import (
    MulticutDataset,
    MulticutTrainer,
    TrainingConfig,
    collate_training_samples,
)


logger = logging.getLogger(__name__)

# Paper Fig. 5(c) x-axis depths (pg 13)
PAPER_DEPTH_GRID: tuple[int, ...] = (1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40)


@dataclass
class Table3VariantResult:
    """Training curve and multi-dataset test results for one Table 3 / Fig. 5 variant."""

    name: str
    use_edge_weights: bool
    use_signed_norm: bool
    use_batch_norm: bool
    train_instances: list[int]
    train_bce: list[float]
    val_instances: list[int]
    val_bce: list[float]
    test_ratios: dict[str, float]
    train_time_s: float


@dataclass
class DepthSweepResult:
    """Optimal objective ratio across datasets for each network depth (Fig. 5c)."""

    depths: list[int]
    iris_ratios: list[float]
    random_ratios: list[float]
    bsds_ratios: list[float]
    total_time_s: float


@dataclass
class CCLAblationTrajectory:
    """No-CCL vs. CCL evaluation curves (Fig. 6a-c)."""

    dataset_name: str
    branch_instances: int
    no_ccl_instances: list[int]
    no_ccl_feasibility: list[float]
    no_ccl_opt_solutions: list[float]
    no_ccl_opt_obj_ratio: list[float]
    ccl_instances: list[int]
    ccl_feasibility: list[float]
    ccl_opt_solutions: list[float]
    ccl_opt_obj_ratio: list[float]
    alpha_target: float
    max_cycle_length: int


# ---------------------------------------------------------------------------
# 1. Table 3 & Fig. 5(a)-(b): Edge-Weighted GCN Ablation on IrisMP (alpha = 0)
# ---------------------------------------------------------------------------


def run_table3_and_fig5ab_ablation(
    *,
    dataset_dir: Path = Path("dataset"),
    train_limit: int = 5_000,
    val_limit: int = 500,
    total_instances: int = 6_000,
    eval_every_instances: int = 500,
    batch_size: int = 50,
    depth: int = 12,
    hidden_dim: int = 128,
    device: str = "auto",
    seed: int = 0,
    num_workers: int = 1,
    threads_per_worker: int = 8,
) -> list[Table3VariantResult]:
    """Train all Table 3 + Fig. 5(a)-(b) GCN variants on IrisMP without CCL (alpha=0)."""

    del num_workers  # Runs sequentially in-process to stay lean on RAM and OpenMP.
    configure_cpu_threads(threads_per_worker)
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    train_ds = MulticutDataset.from_npz(
        dataset_dir / "irismp_train_opt.npz",
        limit=train_limit,
        max_cycle_length=3,
        solve_missing_ilp=False,
    )
    val_ds = MulticutDataset.from_npz(
        dataset_dir / "irismp_validation_opt.npz",
        limit=val_limit,
        max_cycle_length=3,
        solve_missing_ilp=False,
    )
    test_benchmarks = load_all_test_benchmarks(dataset_dir)

    variants = [
        ("- Laplacian", False, False, False),
        ("+ edge weights", True, False, False),
        ("+ signed norm. (= GCN_W)", True, True, False),
        ("- edge weights", False, True, False),
        ("GCN_W_BN", True, True, True),
    ]
    logger.info(
        "[Table 3 / Fig. 5a-b] Training %d GCN variants (instances=%d, bs=%d, threads=%d)...",
        len(variants),
        total_instances,
        batch_size,
        threads_per_worker,
    )

    import tempfile

    results: list[Table3VariantResult] = []
    for name, use_w, use_norm, use_bn in variants:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            cfg = TrainingConfig(
                hidden_dim=hidden_dim,
                num_layers=depth,
                use_edge_weights=use_w,
                use_signed_norm=use_norm,
                use_batch_norm=use_bn,
                alpha=0.0,
                max_cycle_length=3,
                batch_size=batch_size,
                learning_rate=1e-3,
                weight_decay=5e-4,
                total_instances=total_instances,
                eval_every_instances=eval_every_instances,
                eval_compute_raw_ccl=False,
                checkpoint_dir=ckpt_dir,
                seed=seed,
                device=str(dev),
                log_every_steps=0,
            )
            trainer = MulticutTrainer(cfg)
            init_eval = trainer.evaluate(val_ds, alpha=0.0, compute_raw_ccl=False)
            val_inst = [0]
            val_bce = [init_eval.bce_loss]

            history = trainer.fit(train_ds, val_ds)
            train_inst = [s.instances_seen for s in history.train_steps]
            train_bce = [s.bce_loss for s in history.train_steps]
            for v in history.validations:
                val_inst.append(v.instances_seen)
                val_bce.append(v.bce_loss)

            best_ckpt = ckpt_dir / "best_model.pt"
            if best_ckpt.exists():
                trainer.load_checkpoint(best_ckpt, load_optimizer=False)

            test_ratios: dict[str, float] = {}
            for ds_name, (graphs, _) in test_benchmarks.items():
                res = evaluate_gnn_on_dataset(trainer.model, ds_name, graphs, device=dev)
                test_ratios[ds_name] = float(res.opt_obj_ratio)

        elapsed = time.perf_counter() - t0
        r = Table3VariantResult(
            name=name,
            use_edge_weights=use_w,
            use_signed_norm=use_norm,
            use_batch_norm=use_bn,
            train_instances=train_inst,
            train_bce=train_bce,
            val_instances=val_inst,
            val_bce=val_bce,
            test_ratios=test_ratios,
            train_time_s=elapsed,
        )
        results.append(r)
        logger.info(
            "[Table 3] %-26s (%.1fs) | test ratios: %s",
            r.name,
            r.train_time_s,
            {k: round(v, 4) for k, v in r.test_ratios.items()},
        )
        del trainer, history
        gc.collect()

    return results


# ---------------------------------------------------------------------------
# 2. Fig. 5(c): Number of Convolutional Layers (Depth Sweep 1..40 on IrisMP)
# ---------------------------------------------------------------------------


def run_depth_ablation(
    *,
    dataset_dir: Path = Path("dataset"),
    depths: Sequence[int] = PAPER_DEPTH_GRID,
    train_limit: int = 3_000,
    eval_limit: int = 250,
    total_instances: int = 3_000,
    batch_size: int = 50,
    hidden_dim: int = 128,
    device: str = "auto",
    seed: int = 0,
    num_workers: int = 1,
    threads_per_worker: int = 8,
) -> DepthSweepResult:
    """Train ``GCN_W_BN`` on IrisMP at varying depths and evaluate on Iris, Random, BSDS300."""

    del num_workers
    configure_cpu_threads(threads_per_worker)
    t0 = time.perf_counter()
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    train_ds = MulticutDataset.from_npz(
        dataset_dir / "irismp_train_opt.npz",
        limit=train_limit,
        max_cycle_length=3,
        solve_missing_ilp=False,
    )
    iris_eval = load_npz_graph_dicts(dataset_dir / "irismp_test_opt.npz", limit=eval_limit)
    rand_eval = load_npz_graph_dicts(dataset_dir / "randommp_test_opt.npz", limit=eval_limit)
    bsds_path = dataset_dir / "bsds300_test_opt.npz"
    bsds_eval = load_npz_graph_dicts(bsds_path) if bsds_path.exists() else []

    logger.info(
        "[Fig. 5c Depth Sweep] Training %d depths %s sequentially (instances=%d, bs=%d, threads=%d)...",
        len(depths),
        list(depths),
        total_instances,
        batch_size,
        threads_per_worker,
    )
    iris_scores, rand_scores, bsds_scores = [], [], []
    for d in depths:
        td0 = time.perf_counter()
        eff_bs = min(batch_size, 25) if int(d) >= 20 else batch_size
        cfg = TrainingConfig(
            hidden_dim=hidden_dim,
            num_layers=int(d),
            use_edge_weights=True,
            use_signed_norm=True,
            use_batch_norm=True,
            alpha=0.0,
            max_cycle_length=3,
            batch_size=eff_bs,
            learning_rate=1e-3,
            weight_decay=5e-4,
            total_instances=total_instances,
            eval_every_instances=None,
            eval_compute_raw_ccl=False,
            seed=seed,
            device=str(dev),
            log_every_steps=0,
        )
        trainer = MulticutTrainer(cfg)
        trainer.fit(train_ds, val_dataset=None)

        r_i = float(evaluate_gnn_on_dataset(trainer.model, "IrisMP", iris_eval, device=dev).opt_obj_ratio)
        r_r = float(evaluate_gnn_on_dataset(trainer.model, "RandomMP", rand_eval, device=dev).opt_obj_ratio)
        r_b = (
            float(evaluate_gnn_on_dataset(trainer.model, "BSDS300", bsds_eval, device=dev).opt_obj_ratio)
            if bsds_eval
            else float("nan")
        )
        iris_scores.append(r_i)
        rand_scores.append(r_r)
        bsds_scores.append(r_b)
        logger.info(
            "[Fig. 5c Depth=%2d] Iris=%.4f, Random=%.4f, BSDS300=%.4f (%.1fs)",
            int(d),
            r_i,
            r_r,
            r_b,
            time.perf_counter() - td0,
        )
        del trainer
        gc.collect()

    return DepthSweepResult(
        depths=[int(d) for d in depths],
        iris_ratios=iris_scores,
        random_ratios=rand_scores,
        bsds_ratios=bsds_scores,
        total_time_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 3. Fig. 6(a)-(c): Cycle Consistency Loss Ablation (No CCL vs. CCL)
# ---------------------------------------------------------------------------


def run_ccl_ablation_from_checkpoint(
    *,
    dataset_name: str,
    checkpoint_path: Path,
    train_npz: Path,
    val_npz: Path,
    extra_instances: int = 8_000,
    eval_every_instances: int = 1_000,
    ramp_instances: int = 4_000,
    alpha_target: float = 0.01,
    max_cycle_length: int = 6,
    train_limit: int = 2_000,
    val_limit: int = 250,
    batch_size: int = 200,
    device: str = "auto",
    seed: int = 0,
) -> CCLAblationTrajectory:
    """Fork ``No CCL`` and ``CCL`` branches from a pre-CCL checkpoint (Fig. 6a-c)."""

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    cfg_src = ckpt["config"]
    start_inst = int(ckpt.get("instances_seen", 0))

    logger.info(
        "[Fig. 6 | %s] Loading datasets (train_limit=%d, val_limit=%d, l=%d) for branch at %d instances...",
        dataset_name,
        train_limit,
        val_limit,
        max_cycle_length,
        start_inst,
    )
    train_ds = MulticutDataset.from_npz(
        train_npz,
        limit=train_limit,
        max_cycle_length=max_cycle_length,
        precompute_cycles=False,
        solve_missing_ilp=False,
    )
    val_ds = MulticutDataset.from_npz(
        val_npz,
        limit=val_limit,
        max_cycle_length=max_cycle_length,
        precompute_cycles=False,
        solve_missing_ilp=False,
    )

    def _run_branch(use_ccl: bool) -> tuple[list[int], list[float], list[float], list[float]]:
        tag = "CCL" if use_ccl else "No CCL"
        branch_cfg = TrainingConfig(
            hidden_dim=int(cfg_src["hidden_dim"]),
            num_layers=int(cfg_src["num_layers"]),
            mlp_hidden_dims=tuple(cfg_src["mlp_hidden_dims"]),
            use_edge_weights=bool(cfg_src.get("use_edge_weights", True)),
            use_signed_norm=bool(cfg_src.get("use_signed_norm", True)),
            use_batch_norm=bool(cfg_src.get("use_batch_norm", True)),
            alpha=(alpha_target if use_ccl else 0.0),
            max_cycle_length=max_cycle_length,
            only_cut_edges=True,
            ccl_start_instances=start_inst,
            ccl_ramp_instances=(ramp_instances if use_ccl else 0),
            batch_size=batch_size,
            learning_rate=float(cfg_src.get("learning_rate", 1e-3)),
            weight_decay=float(cfg_src.get("weight_decay", 5e-4)),
            total_instances=start_inst + extra_instances,
            eval_every_instances=eval_every_instances,
            eval_compute_raw_ccl=False,
            seed=seed,
            device=str(dev),
            log_every_steps=max(1, eval_every_instances // batch_size),
        )
        trainer = MulticutTrainer(branch_cfg)
        trainer.load_checkpoint(checkpoint_path, load_optimizer=True)

        m0 = trainer.evaluate(val_ds, alpha=0.0, compute_raw_ccl=False)
        inst_list = [start_inst]
        feas_list = [m0.raw_feasibility_ratio]
        opt_sol_list = [m0.optimal_solution_ratio]
        ratio_list = [m0.optimal_objective_ratio]

        logger.info(
            "[Fig. 6 | %s | %s] Start @ %d: feas=%.4f, opt_sol=%.4f, ratio=%.4f",
            dataset_name,
            tag,
            start_inst,
            m0.raw_feasibility_ratio,
            m0.optimal_solution_ratio,
            m0.optimal_objective_ratio,
        )
        history = trainer.fit(train_ds, val_ds)
        for m in history.validations:
            inst_list.append(m.instances_seen)
            feas_list.append(m.raw_feasibility_ratio)
            opt_sol_list.append(m.optimal_solution_ratio)
            ratio_list.append(m.optimal_objective_ratio)
        logger.info(
            "[Fig. 6 | %s | %s] End @ %d: feas=%.4f, opt_sol=%.4f, ratio=%.4f",
            dataset_name,
            tag,
            inst_list[-1],
            feas_list[-1],
            opt_sol_list[-1],
            ratio_list[-1],
        )
        return inst_list, feas_list, opt_sol_list, ratio_list

    no_inst, no_feas, no_opt, no_ratio = _run_branch(use_ccl=False)
    ccl_inst, ccl_feas, ccl_opt, ccl_ratio = _run_branch(use_ccl=True)

    return CCLAblationTrajectory(
        dataset_name=dataset_name,
        branch_instances=start_inst,
        no_ccl_instances=no_inst,
        no_ccl_feasibility=no_feas,
        no_ccl_opt_solutions=no_opt,
        no_ccl_opt_obj_ratio=no_ratio,
        ccl_instances=ccl_inst,
        ccl_feasibility=ccl_feas,
        ccl_opt_solutions=ccl_opt,
        ccl_opt_obj_ratio=ccl_ratio,
        alpha_target=alpha_target,
        max_cycle_length=max_cycle_length,
    )


# ---------------------------------------------------------------------------
# 4. Meaningful Embeddings (Fig. 1, pg 2 & Fig. 13, pg 27)
# ---------------------------------------------------------------------------


def _compute_pca_2d(embeddings: np.ndarray) -> np.ndarray:
    """Project ``(N, F)`` embeddings onto their top 2 principal components via SVD."""

    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T


def _ordered_cosine_similarity(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise cosine similarity matrix and hierarchical similarity ordering."""

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    normed = embeddings / norms
    sim = np.clip(normed @ normed.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(0.5 * (dist + dist.T), checks=False)
    order = leaves_list(linkage(condensed, method="average"))
    return sim, order


def _select_showcase_irismp_graph(
    model: MulticutNeuralNetwork,
    iris_graphs: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> tuple[int, dict[str, Any]]:
    """Choose a visually rich IrisMP test graph (3 clusters, ~20 nodes, near-optimal)."""

    best_candidate: tuple[float, int, dict[str, Any]] | None = None
    fallback: tuple[int, dict[str, Any]] | None = None

    with torch.no_grad():
        for idx, g_dict in enumerate(iris_graphs[:200]):
            n_nodes = len(g_dict["nodes"])
            g = graph_from_dict(g_dict, dtype=torch.float32, device=device)
            out = model.forward_graph(g, round_solution=True)
            assert out.rounding is not None
            feas = out.rounding.feasible_labels.detach().cpu().numpy()
            comp = out.rounding.component_ids.detach().cpu().numpy()
            _, comp_compact = np.unique(comp, return_inverse=True)
            n_clusters = int(comp_compact.max()) + 1
            pred_cost = compute_multicut_objective(g_dict["edge_weights"], feas)
            opt_cost = float(g_dict["optimal_cost"])
            ratio = compute_optimal_objective_ratio(pred_cost, opt_cost)
            opt_labels = np.asarray(g_dict["optimal_solution"], dtype=np.int8)
            diff_edges = int((feas != opt_labels).sum())

            info = {
                "graph_dict": g_dict,
                "embeddings": out.node_embeddings.detach().cpu().numpy(),
                "pred_labels": feas,
                "pred_clusters": comp_compact,
                "pred_cost": pred_cost,
                "opt_labels": opt_labels,
                "opt_cost": opt_cost,
                "ratio": ratio,
                "n_clusters": n_clusters,
                "diff_edges": diff_edges,
            }
            if idx == 0:
                fallback = (idx, info)

            # Prefer ~20-22 nodes, 3 clusters, near-optimal (0.96 <= ratio < 0.9999) like Fig. 1!
            if 18 <= n_nodes <= 23 and n_clusters == 3 and 0.96 <= ratio < 0.9999:
                score = abs(n_nodes - 21) * 0.1 + abs(ratio - 0.988)
                if best_candidate is None or score < best_candidate[0]:
                    best_candidate = (score, idx, info)

    if best_candidate is not None:
        return best_candidate[1], best_candidate[2]
    assert fallback is not None
    return fallback


def _component_ids_from_labels(num_nodes: int, edges: np.ndarray, labels: np.ndarray) -> np.ndarray:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    uncut = np.flatnonzero(labels == 0)
    if uncut.size == 0:
        return np.arange(num_nodes, dtype=np.int32)
    adj = csr_matrix(
        (np.ones(uncut.size, dtype=np.int8), (edges[uncut, 0], edges[uncut, 1])),
        shape=(num_nodes, num_nodes),
    )
    _, comp = connected_components(adj, directed=False, return_labels=True)
    _, compact = np.unique(comp, return_inverse=True)
    return compact.astype(np.int32)


def _draw_signed_clustered_graph(
    ax: plt.Axes,
    coords: np.ndarray,
    edges: np.ndarray,
    weights: np.ndarray,
    clusters: np.ndarray,
    palette: Sequence[str],
    title: str,
) -> None:
    max_abs_w = float(np.max(np.abs(weights))) if len(weights) > 0 else 1.0
    # Draw negative edges (red) underneath positive edges (black)
    for is_pos in (False, True):
        for (u, v), w in zip(edges.tolist(), weights.tolist()):
            if (w >= 0) != is_pos:
                continue
            alpha = 0.15 + 0.65 * (abs(w) / max_abs_w)
            color = "#1f1f1f" if is_pos else "#d62728"
            lw = 0.8 + 1.0 * (abs(w) / max_abs_w) if is_pos else 0.6 + 0.7 * (abs(w) / max_abs_w)
            ax.plot(
                [coords[u, 0], coords[v, 0]],
                [coords[u, 1], coords[v, 1]],
                color=color,
                alpha=alpha,
                linewidth=lw,
                zorder=1 if not is_pos else 2,
            )

    for i in range(len(coords)):
        c = palette[int(clusters[i]) % len(palette)]
        ax.scatter(
            coords[i, 0],
            coords[i, 1],
            s=115,
            color=c,
            edgecolors="black",
            linewidths=0.8,
            zorder=4,
        )
        ax.text(
            coords[i, 0],
            coords[i, 1],
            str(i),
            ha="center",
            va="center",
            fontsize=6.5,
            fontweight="bold",
            color="black",
            zorder=5,
        )
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _draw_graph_cut(
    ax: plt.Axes,
    coords: np.ndarray,
    edges: np.ndarray,
    cut_labels: np.ndarray,
    title: str,
) -> None:
    for (u, v), y in zip(edges.tolist(), cut_labels.tolist()):
        if y == 1:
            ax.plot(
                [coords[u, 0], coords[v, 0]],
                [coords[u, 1], coords[v, 1]],
                color="#b0b0b0",
                linestyle=":",
                linewidth=0.7,
                alpha=0.55,
                zorder=1,
            )
        else:
            ax.plot(
                [coords[u, 0], coords[v, 0]],
                [coords[u, 1], coords[v, 1]],
                color="#111111",
                linestyle="-",
                linewidth=1.1,
                alpha=0.85,
                zorder=2,
            )
    ax.scatter(coords[:, 0], coords[:, 1], s=28, facecolors="white", edgecolors="black", linewidths=0.8, zorder=3)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def generate_meaningful_embeddings_figures(
    *,
    iris_ckpt_path: Path = Path("checkpoints/irismp/best_model.pt"),
    dataset_dir: Path = Path("dataset"),
    figures_dir: Path = Path("results/figures"),
    device: str = "auto",
) -> dict[str, Any]:
    """Generate Paper Fig. 1 (pg 2) and Fig. 13 (pg 27) node embedding visualizations."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    model, _ = load_trained_multicut_model(iris_ckpt_path, device=dev)
    iris_test = load_npz_graph_dicts(dataset_dir / "irismp_test_opt.npz", limit=250)

    showcase_idx, info = _select_showcase_irismp_graph(model, iris_test, dev)
    g_dict = info["graph_dict"]
    coords = np.asarray(g_dict["nodes"], dtype=np.float64)
    edges = np.asarray(g_dict["edges"], dtype=np.int64)
    weights = np.asarray(g_dict["edge_weights"], dtype=np.float64)
    embeddings = info["embeddings"]
    pred_clusters = info["pred_clusters"]
    opt_clusters = _component_ids_from_labels(len(coords), edges, info["opt_labels"])

    pca_2d = _compute_pca_2d(embeddings)
    sim_mat, order = _ordered_cosine_similarity(embeddings)
    sim_ordered = sim_mat[np.ix_(order, order)]

    palette = ["#377eb8", "#7fc97f", "#d9d9d9", "#ff7f00", "#984ea3", "#e41a1c"]

    # --- Figure 1 (pg 2): (a) Clustered nodes + Cosine Similarity, (b) Node emb. PCA ---
    fig = plt.figure(figsize=(13.6, 4.6), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 1.15], wspace=0.44)

    ax_graph = fig.add_subplot(gs[0, 0])
    _draw_signed_clustered_graph(
        ax_graph,
        coords,
        edges,
        weights,
        pred_clusters,
        palette,
        f"(a) Clustered nodes (IrisMP #{showcase_idx}, w={info['pred_cost']:.1f}, opt={info['opt_cost']:.1f})",
    )

    ax_sim = fig.add_subplot(gs[0, 1])
    im = ax_sim.imshow(sim_ordered, cmap="bwr_r", vmin=-1.0, vmax=1.0, aspect="equal")
    ax_sim.set_xticks(range(len(order)))
    ax_sim.set_yticks(range(len(order)))
    ax_sim.set_xticklabels([str(i) for i in order], fontsize=6.5, rotation=90)
    ax_sim.set_yticklabels([str(i) for i in order], fontsize=6.5)
    ax_sim.xaxis.tick_top()
    ax_sim.set_title("Ordered cosine similarity", fontsize=10, pad=18)
    cbar = fig.colorbar(im, ax=ax_sim, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)

    ax_pca = fig.add_subplot(gs[0, 2])
    unique_c = sorted(set(pred_clusters.tolist()))
    for c_id in unique_c:
        mask = pred_clusters == c_id
        ax_pca.scatter(
            pca_2d[mask, 0],
            pca_2d[mask, 1],
            s=42,
            color=palette[c_id % len(palette)],
            edgecolors="black",
            linewidths=0.4,
            label=f"Cluster {c_id}",
            zorder=3,
        )
    for i in range(len(coords)):
        ax_pca.text(
            pca_2d[i, 0] + 0.05,
            pca_2d[i, 1] + 0.04,
            str(i),
            fontsize=7.5,
            zorder=4,
        )
    ax_pca.set_xlabel("PC1", fontsize=9.5)
    ax_pca.set_ylabel("PC2", fontsize=9.5)
    ax_pca.set_title("(b) Node emb. PCA (Clustering by model)", fontsize=10)
    ax_pca.grid(True, linestyle="--", alpha=0.45)
    ax_pca.legend(loc="best", fontsize=8, framealpha=0.9)

    fig1_path = figures_dir / "fig1_meaningful_embeddings.png"
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 13 (Appendix G, pg 27): Full 6-panel diagnostic ---
    fig13, axes = plt.subplots(3, 2, figsize=(10.5, 12.5), dpi=180)
    _draw_graph_cut(axes[0, 0], coords, edges, info["pred_labels"], f"(a) Graph cut by model (w={info['pred_cost']:.2f})")
    _draw_graph_cut(axes[0, 1], coords, edges, info["opt_labels"], f"(b) Optimal solution (w={info['opt_cost']:.2f})")
    _draw_signed_clustered_graph(axes[1, 0], coords, edges, weights, pred_clusters, palette, "(c) Node clustering by model")
    _draw_signed_clustered_graph(axes[1, 1], coords, edges, weights, opt_clusters, palette, "(d) Optimal solution clustering")

    ax_e = axes[2, 0]
    for c_id in unique_c:
        mask = pred_clusters == c_id
        ax_e.scatter(
            pca_2d[mask, 0],
            pca_2d[mask, 1],
            s=45,
            color=palette[c_id % len(palette)],
            edgecolors="black",
            linewidths=0.4,
            label=f"Cluster {c_id}",
            zorder=3,
        )
    for i in range(len(coords)):
        ax_e.text(pca_2d[i, 0] + 0.05, pca_2d[i, 1] + 0.04, str(i), fontsize=7.5, zorder=4)
    ax_e.set_xlabel("PC1")
    ax_e.set_ylabel("PC2")
    ax_e.set_title("(e) Node embeddings 2D PCA (model clusters)", fontsize=10)
    ax_e.grid(True, linestyle="--", alpha=0.45)
    ax_e.legend(loc="best", fontsize=8)

    ax_f = axes[2, 1]
    im_f = ax_f.imshow(sim_ordered, cmap="bwr_r", vmin=-1.0, vmax=1.0, aspect="equal")
    ax_f.set_xticks(range(len(order)))
    ax_f.set_yticks(range(len(order)))
    ax_f.set_xticklabels([str(i) for i in order], fontsize=6.5, rotation=90)
    ax_f.set_yticklabels([str(i) for i in order], fontsize=6.5)
    ax_f.xaxis.tick_top()
    ax_f.set_title("(f) Cosine similarity between node embeddings", fontsize=10, pad=18)
    fig13.colorbar(im_f, ax=ax_f, fraction=0.046, pad=0.04)

    fig13.suptitle(
        f"GCN_W_BN Meaningful Node Embeddings on IrisMP Test Graph #{showcase_idx} "
        f"(ratio={info['ratio']:.4f}, clusters={info['n_clusters']}, diff_edges={info['diff_edges']})",
        fontsize=11.5,
        y=0.995,
    )
    fig13.tight_layout(rect=(0, 0, 1, 0.98))
    fig13_path = figures_dir / "fig13_embedding_details.png"
    fig13.savefig(fig13_path, bbox_inches="tight")
    plt.close(fig13)

    logger.info(
        "[Meaningful Embeddings] Saved '%s' and '%s' (IrisMP #%d, w=%.2f vs opt=%.2f, ratio=%.4f)",
        fig1_path,
        fig13_path,
        showcase_idx,
        info["pred_cost"],
        info["opt_cost"],
        info["ratio"],
    )
    return {
        "showcase_graph_index": showcase_idx,
        "num_nodes": int(len(coords)),
        "num_edges": int(len(edges)),
        "pred_cost": float(info["pred_cost"]),
        "opt_cost": float(info["opt_cost"]),
        "opt_obj_ratio": float(info["ratio"]),
        "num_clusters": int(info["n_clusters"]),
        "diff_edges_vs_opt": int(info["diff_edges"]),
        "fig1_path": str(fig1_path),
        "fig13_path": str(fig13_path),
    }


# ---------------------------------------------------------------------------
# 5. Paper Figure Plotting (Fig. 5, Fig. 6, Table 1 & Table 2 Comparisons)
# ---------------------------------------------------------------------------


def plot_fig5(
    table3_results: Sequence[Table3VariantResult],
    depth_result: DepthSweepResult,
    output_path: Path = Path("results/figures/fig5_gcn_variants_and_depth.png"),
) -> Path:
    """Generate Paper Fig. 5 (pg 13): (a) Training Loss, (b) Eval Loss, (c) Network Depth."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), dpi=180)

    by_name = {r.name: r for r in table3_results}
    gcn_base_key = "- edge weights" if "- edge weights" in by_name else "- Laplacian"
    plot_variants = [
        (gcn_base_key, "GCN", "#1f77b4"),
        ("+ signed norm. (= GCN_W)", "GCN_W", "#ff7f0e"),
        ("GCN_W_BN", "GCN_W_BN", "#2ca02c"),
    ]

    # (a) Training Loss (BCE)
    ax0 = axes[0]
    for key, label, color in plot_variants:
        if key not in by_name:
            continue
        r = by_name[key]
        xs = np.asarray(r.train_instances, dtype=np.float64) / 1e3
        ys = np.asarray(r.train_bce, dtype=np.float64)
        # Light raw curve + moving average like Paper Fig. 5
        ax0.plot(xs, ys, color=color, alpha=0.25, linewidth=0.9)
        if len(ys) >= 5:
            win = min(11, len(ys) if len(ys) % 2 == 1 else len(ys) - 1)
            kernel = np.ones(win) / win
            smooth = np.convolve(ys, kernel, mode="valid")
            pad = win // 2
            ax0.plot(xs[pad : pad + len(smooth)], smooth, color=color, label=label, linewidth=1.8)
        else:
            ax0.plot(xs, ys, color=color, label=label, linewidth=1.8)
    ax0.set_title("(a) Training Loss (BCE)", fontsize=10.5)
    ax0.set_xlabel("k graphs (IrisMP)", fontsize=9.5)
    ax0.set_ylabel("BCE Loss", fontsize=9.5)
    ax0.grid(True, linestyle="--", alpha=0.45)
    ax0.legend(loc="best", fontsize=8.5)

    # (b) Evaluation Loss (BCE)
    ax1 = axes[1]
    for key, label, color in plot_variants:
        if key not in by_name:
            continue
        r = by_name[key]
        xs = np.asarray(r.val_instances, dtype=np.float64) / 1e3
        ys = np.asarray(r.val_bce, dtype=np.float64)
        ax1.plot(xs, ys, color=color, label=label, linewidth=1.8, marker="o", markersize=3)
    ax1.set_title("(b) Evaluation Loss (BCE)", fontsize=10.5)
    ax1.set_xlabel("k graphs (IrisMP)", fontsize=9.5)
    ax1.set_ylabel("BCE Loss", fontsize=9.5)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="best", fontsize=8.5)

    # (c) Network Depth
    ax2 = axes[2]
    ds = depth_result.depths
    ax2.plot(ds, depth_result.iris_ratios, color="#1f77b4", marker="o", markersize=4, linewidth=1.8, label="Iris")
    ax2.plot(ds, depth_result.random_ratios, color="#ff7f0e", marker="s", markersize=4, linewidth=1.8, label="Random")
    if not all(np.isnan(depth_result.bsds_ratios)):
        ax2.plot(ds, depth_result.bsds_ratios, color="#2ca02c", marker="^", markersize=4, linewidth=1.8, label="BSDS300")
    ax2.set_title("(c) Network Depth (GCN_W_BN)", fontsize=10.5)
    ax2.set_xlabel("Depth", fontsize=9.5)
    ax2.set_ylabel("Opt. obj. ratio", fontsize=9.5)
    ax2.set_xticks(ds)
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("[Figures] Saved Paper Fig. 5 reproduction to '%s'", output_path)
    return output_path


def plot_fig6(
    traj: CCLAblationTrajectory,
    output_path: Path,
) -> Path:
    """Generate Paper Fig. 6 (pg 13): (a) Feasibility, (b) Opt. Solutions, (c) Opt. obj. ratio."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=180)

    max_inst = max(traj.ccl_instances)
    min_inst = min(traj.ccl_instances)
    span_inst = max_inst - min_inst
    if min_inst >= 100_000 and span_inst < 0.05 * max_inst:
        base_m = traj.branch_instances / 1e6
        x_no = (np.asarray(traj.no_ccl_instances, dtype=np.float64) - traj.branch_instances) / 1e3
        x_ccl = (np.asarray(traj.ccl_instances, dtype=np.float64) - traj.branch_instances) / 1e3
        x_branch = 0.0
        unit = f"Extra k graphs (after {base_m:.2f}M)"
        branch_desc = f"{base_m:.2f}M graphs"
    else:
        scale = 1e6 if max_inst >= 500_000 else 1e3
        unit = "M graphs" if scale == 1e6 else "k graphs"
        x_no = np.asarray(traj.no_ccl_instances, dtype=np.float64) / scale
        x_ccl = np.asarray(traj.ccl_instances, dtype=np.float64) / scale
        x_branch = traj.branch_instances / scale
        branch_desc = f"{x_branch:.3g} {unit}"

    panels = [
        (axes[0], "(a) Feasibility", traj.no_ccl_feasibility, traj.ccl_feasibility, "Feasibility ratio (pre-rounding)"),
        (axes[1], "(b) Opt. Solutions", traj.no_ccl_opt_solutions, traj.ccl_opt_solutions, "Optimal solutions ratio"),
        (axes[2], "(c) Opt. obj. ratio", traj.no_ccl_opt_obj_ratio, traj.ccl_opt_obj_ratio, "Opt. obj. ratio (post-rounding)"),
    ]

    for ax, title, y_no, y_ccl, ylabel in panels:
        ax.plot(x_no, y_no, color="#1f77b4", marker="o", markersize=3.5, linewidth=1.8, label="No CCL")
        ax.plot(x_ccl, y_ccl, color="#ff7f0e", marker="s", markersize=3.5, linewidth=1.8, label=f"CCL (α={traj.alpha_target:g}, l={traj.max_cycle_length})")
        ax.axvline(x_branch, color="gray", linestyle=":", linewidth=1.2, alpha=0.8)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(unit, fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.0)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="best", fontsize=8.0)

    fig.suptitle(
        f"Cycle Consistency Loss Ablation on {traj.dataset_name} (GCN_W_BN, CCL applied after {branch_desc})",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("[Figures] Saved Paper Fig. 6 reproduction to '%s'", output_path)
    return output_path


def plot_section41_comparison_figures(
    section41_json_path: Path = Path("results/section4_1_results.json"),
    figures_dir: Path = Path("results/figures"),
) -> tuple[Path, Path]:
    """Generate visual comparison charts for Section 4.1 Table 1 & Table 2 (Ours vs. Paper)."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(section41_json_path.read_text(encoding="utf-8"))
    t1_rows = data["table1"]
    t2_rows = data.get("table2", [])

    # --- Chart 1: Table 1 Ours vs. Paper on the best trained models + key baselines ---
    focus_keys = [
        "IrisMP/GCN_W_BN",
        "RandomMP/GCN_W_BN",
        "RandomMP/LR",
        "RandomMP/MLP",
        "GAEC",
        "LP solver",
    ]
    row_map = {r["key"]: r for r in t1_rows}
    active_keys = [k for k in focus_keys if k in row_map]

    fig1, axes1 = plt.subplots(2, 3, figsize=(14.0, 7.6), dpi=180, sharey=True)
    axes_flat = axes1.ravel()
    datasets_plus = list(TEST_DATASET_ORDER) + ["h.mean"]

    for ax, ds in zip(axes_flat, datasets_plus):
        x = np.arange(len(active_keys))
        w = 0.36
        ours_vals: list[float] = []
        paper_vals: list[float] = []
        for k in active_keys:
            r = row_map[k]
            if ds == "h.mean":
                ov = r["h_mean"]
            else:
                ov = r["per_dataset"].get(ds, {}).get("opt_obj_ratio")
            pv = PAPER_TABLE1_RESULTS.get(k, {}).get(ds)
            ours_vals.append(float(ov) if isinstance(ov, (int, float)) else 0.0)
            paper_vals.append(float(pv) if isinstance(pv, (int, float)) else 0.0)

        ax.bar(x - w / 2, ours_vals, width=w, color="#2b6cb0", label="Ours")
        ax.bar(x + w / 2, paper_vals, width=w, color="#ed8936", alpha=0.85, label="Paper (Table 1)")
        ax.set_title(ds, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [k.replace("IrisMP/", "Iris\n").replace("RandomMP/", "Rand\n") for k in active_keys],
            fontsize=7.5,
        )
        ax.set_ylim(0.0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.45)

    axes_flat[0].set_ylabel("Optimal objective ratio (↑)")
    axes_flat[3].set_ylabel("Optimal objective ratio (↑)")
    axes_flat[0].legend(loc="lower right", fontsize=8.5)
    fig1.suptitle("Section 4.1 Table 1 Comparison: Ours vs. Paper (Jung & Keuper 2022)", fontsize=12, y=0.99)
    fig1.tight_layout(rect=(0, 0, 1, 0.96))
    t1_fig = figures_dir / "fig_table1_ours_vs_paper.png"
    fig1.savefig(t1_fig, bbox_inches="tight")
    plt.close(fig1)

    # --- Chart 2: Table 2 Scalability (Runtime [ms] & Objective vs. Nodes) ---
    fig2, (ax_rt, ax_obj) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=180)
    solvers_t2 = [
        ("GAEC", "gaec_ms", "gaec_obj", "#2ca02c", "o"),
        ("LP", "lp_ms", "lp_obj", "#d62728", "^"),
        ("ILP", "ilp_ms", "ilp_obj", "#9467bd", "s"),
        ("GCN_W_BN", "gcn_ms", "gcn_obj", "#1f77b4", "D"),
    ]
    for label, ms_key, obj_key, color, marker in solvers_t2:
        xs_m, ys_m = [], []
        xs_o, ys_o = [], []
        for r in t2_rows:
            if isinstance(r[ms_key], (int, float)):
                xs_m.append(r["num_nodes"])
                ys_m.append(max(0.1, float(r[ms_key])))
            if isinstance(r[obj_key], (int, float)):
                xs_o.append(r["num_nodes"])
                ys_o.append(abs(float(r[obj_key])))
        if xs_m:
            ax_rt.loglog(xs_m, ys_m, color=color, marker=marker, linewidth=2.0, markersize=5.5, label=f"{label} (Ours)")
        if xs_o:
            ax_obj.loglog(xs_o, ys_o, color=color, marker=marker, linewidth=2.0, markersize=5.5, label=f"{label} (Ours)")

        # Overlay Paper Table 2 reference as dashed lines
        pxs, pys = [], []
        for n_ref, ref_dict in sorted(PAPER_TABLE2_RESULTS.items()):
            p_ms = ref_dict[label][0]
            if isinstance(p_ms, (int, float)):
                pxs.append(n_ref)
                pys.append(max(0.1, float(p_ms)))
        if pxs:
            ax_rt.loglog(pxs, pys, color=color, linestyle="--", alpha=0.5, linewidth=1.2, label=f"{label} (Paper)")

    ax_rt.set_title("(a) Wall-clock Runtime [ms] vs. Graph Size (↓)", fontsize=10.5)
    ax_rt.set_xlabel("Number of Nodes |V|", fontsize=9.5)
    ax_rt.set_ylabel("Runtime [ms]", fontsize=9.5)
    ax_rt.grid(True, which="both", linestyle="--", alpha=0.4)
    ax_rt.legend(loc="upper left", fontsize=7.5, ncol=2)

    ax_obj.set_title("(b) Objective Magnitude |c(y)| vs. Graph Size (↑ better)", fontsize=10.5)
    ax_obj.set_xlabel("Number of Nodes |V|", fontsize=9.5)
    ax_obj.set_ylabel("|Objective value|", fontsize=9.5)
    ax_obj.grid(True, which="both", linestyle="--", alpha=0.4)
    ax_obj.legend(loc="upper left", fontsize=8.5)

    fig2.suptitle("Section 4.1 Table 2 Scalability Study: Growing RandomMP Graphs", fontsize=11.5, y=1.01)
    fig2.tight_layout()
    t2_fig = figures_dir / "fig_table2_scalability.png"
    fig2.savefig(t2_fig, bbox_inches="tight")
    plt.close(fig2)

    logger.info("[Figures] Saved Section 4.1 comparison plots: '%s', '%s'", t1_fig, t2_fig)
    return t1_fig, t2_fig


# ---------------------------------------------------------------------------
# Formatted Section 4.2 Ablation Log
# ---------------------------------------------------------------------------


def format_table3_and_ablations_log(
    table3_results: Sequence[Table3VariantResult],
    depth_result: DepthSweepResult,
    ccl_trajs: Sequence[CCLAblationTrajectory],
    emb_summary: Mapping[str, Any],
) -> str:
    """Format Table 3 (Ours vs. Paper) and Section 4.2 ablation findings."""

    w_line = 124
    lines: list[str] = [
        "=" * w_line,
        f"{'TABLE 3 (OURS vs. PAPER, pg 14): Edge-Weighted GCN Ablation on IrisMP without CCL (alpha=0) [Ours / Paper (Delta)]':^{w_line}}",
        "=" * w_line,
        f"{'Variant':<26} | {'IrisMP':^17} | {'RandomMP':^17} | {'BSDS300':^17} | {'CREMI':^17} | {'Knott':^17}",
        "-" * w_line,
    ]

    for r in table3_results:
        ref = PAPER_TABLE3_RESULTS.get(r.name, {})
        cells: list[str] = []
        for ds in TEST_DATASET_ORDER:
            ov = r.test_ratios.get(ds)
            pv = ref.get(ds)
            if ov is not None and pv is not None:
                cells.append(f"{ov:.2f}/{pv:.2f}({ov - pv:+.2f})")
            elif ov is not None:
                cells.append(f"{ov:.2f}/   -      ")
            else:
                cells.append(f"{'-':^17}")
        lines.append(f"{r.name:<26} | " + " | ".join(f"{c:^17}" for c in cells))

    lines.append("-" * w_line)
    lines.append("Paper Table 3 reference baselines (GIN0, MPNN):")
    for ref_name in ("GIN0", "MPNN"):
        ref = PAPER_TABLE3_RESULTS[ref_name]
        cells = [f"{ref[ds]:^17.2f}" for ds in TEST_DATASET_ORDER]
        lines.append(f"  {ref_name:<24} | " + " | ".join(cells))
    lines.append("=" * w_line)

    # Fig. 5(c) Depth sweep summary table
    lines.extend(
        [
            "",
            "-" * 80,
            f"{'FIG. 5(c): Number of Convolutional Layers (GCN_W_BN trained on IrisMP)':^80}",
            "-" * 80,
            f"{'Depth':>6} | {'IrisMP':>12} | {'RandomMP':>12} | {'BSDS300':>12}",
            "-" * 80,
        ]
    )
    for d, r_i, r_r, r_b in zip(
        depth_result.depths,
        depth_result.iris_ratios,
        depth_result.random_ratios,
        depth_result.bsds_ratios,
    ):
        b_str = f"{r_b:>12.4f}" if not np.isnan(r_b) else f"{'N/A':>12}"
        lines.append(f"{d:>6d} | {r_i:>12.4f} | {r_r:>12.4f} | {b_str}")
    lines.append("-" * 80)

    # Fig. 6 CCL ablation summary
    for traj in ccl_trajs:
        lines.extend(
            [
                "",
                "-" * 100,
                f"{f'FIG. 6 ({traj.dataset_name}): Cycle Consistency Loss Ablation (No CCL vs. CCL, alpha={traj.alpha_target}, l={traj.max_cycle_length})':^100}",
                "-" * 100,
                f"{'Instances':>12} | {'Feas(NoCCL)':>11} {'Feas(CCL)':>10} | "
                f"{'Opt(NoCCL)':>10} {'Opt(CCL)':>10} | {'Ratio(NoCCL)':>12} {'Ratio(CCL)':>11}",
                "-" * 100,
            ]
        )
        for inst, fn, fc, on, oc, rn, rc in zip(
            traj.no_ccl_instances,
            traj.no_ccl_feasibility,
            traj.ccl_feasibility,
            traj.no_ccl_opt_solutions,
            traj.ccl_opt_solutions,
            traj.no_ccl_opt_obj_ratio,
            traj.ccl_opt_obj_ratio,
        ):
            lines.append(
                f"{inst:>12,d} | {fn:>11.4f} {fc:>10.4f} | {on:>10.4f} {oc:>10.4f} | {rn:>12.4f} {rc:>11.4f}"
            )
        lines.append("-" * 100)

    # Meaningful embeddings summary
    lines.extend(
        [
            "",
            "-" * 92,
            f"{'MEANINGFUL EMBEDDINGS (Fig. 1, pg 2 & Fig. 13, pg 27; Section 4.2 pg 14-15)':^92}",
            "-" * 92,
            f"  Showcase IrisMP test graph : #{emb_summary['showcase_graph_index']} "
            f"(|V|={emb_summary['num_nodes']}, |E|={emb_summary['num_edges']})",
            f"  Model objective w(y)       : {emb_summary['pred_cost']:.4f}",
            f"  Optimal objective w(y~)    : {emb_summary['opt_cost']:.4f}",
            f"  Optimal objective ratio    : {emb_summary['opt_obj_ratio']:.4f}",
            f"  Predicted clusters         : {emb_summary['num_clusters']} "
            f"(edges differing from OPT: {emb_summary['diff_edges_vs_opt']})",
            f"  Generated figures          : {emb_summary['fig1_path']}, {emb_summary['fig13_path']}",
            "-" * 92,
        ]
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Section 4.2 Ablation Studies & Generate Paper Figures (Figs. 1, 5, 6, 13)."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--iris-ckpt", type=Path, default=Path("checkpoints/irismp/best_model.pt"))
    parser.add_argument(
        "--random-last-ckpt",
        type=Path,
        default=Path("results/eval_snapshots/randommp_last_checkpoint.pt"),
    )
    parser.add_argument("--section41-json", type=Path, default=Path("results/section4_1_results.json"))
    parser.add_argument("--log-file", type=Path, default=Path("results/section4_2_ablations.log"))
    parser.add_argument("--json-file", type=Path, default=Path("results/section4_2_results.json"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--threads", type=int, default=8)
    # Practical ablation budgets (override for full paper budgets)
    parser.add_argument("--table3-instances", type=int, default=6_000)
    parser.add_argument("--table3-eval-every", type=int, default=500)
    parser.add_argument("--table3-batch-size", type=int, default=50)
    parser.add_argument("--depth-instances", type=int, default=4_000)
    parser.add_argument("--depth-batch-size", type=int, default=50)
    parser.add_argument("--ccl-random-extra", type=int, default=2_000)
    parser.add_argument("--ccl-random-eval-every", type=int, default=400)
    parser.add_argument("--ccl-random-batch-size", type=int, default=50)
    parser.add_argument("--ccl-random-max-len", type=int, default=8)
    parser.add_argument("--ccl-iris-warmup", type=int, default=3_000)
    parser.add_argument("--ccl-iris-extra", type=int, default=3_000)
    parser.add_argument("--ccl-iris-eval-every", type=int, default=500)
    parser.add_argument("--ccl-iris-batch-size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def run_irismp_ccl_ablation_fresh_fork(
    *,
    dataset_dir: Path,
    warmup_instances: int = 3_000,
    extra_instances: int = 3_000,
    eval_every_instances: int = 500,
    batch_size: int = 50,
    alpha_target: float = 0.001,
    device: str = "auto",
    seed: int = 0,
) -> CCLAblationTrajectory:
    """Train pure-BCE IrisMP warmup then fork No-CCL vs CCL (demonstrating Fig. 6 trade-off)."""

    import tempfile

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    train_ds = MulticutDataset.from_npz(
        dataset_dir / "irismp_train_opt.npz",
        limit=3_000,
        max_cycle_length=3,
        solve_missing_ilp=False,
    )
    val_ds = MulticutDataset.from_npz(
        dataset_dir / "irismp_validation_opt.npz",
        limit=400,
        max_cycle_length=3,
        solve_missing_ilp=False,
    )
    warm_cfg = TrainingConfig(
        hidden_dim=128,
        num_layers=12,
        use_edge_weights=True,
        use_signed_norm=True,
        use_batch_norm=True,
        alpha=0.0,
        max_cycle_length=3,
        batch_size=batch_size,
        learning_rate=1e-3,
        weight_decay=5e-4,
        total_instances=warmup_instances,
        eval_every_instances=eval_every_instances,
        eval_compute_raw_ccl=False,
        seed=seed,
        device=str(dev),
        log_every_steps=0,
    )
    logger.info("[Fig. 6 | IrisMP] Running pure-BCE warmup (%d graphs, alpha=0)...", warmup_instances)
    warm_trainer = MulticutTrainer(warm_cfg)
    warm_hist = warm_trainer.fit(train_ds, val_ds)
    pre_inst = [m.instances_seen for m in warm_hist.validations[:-1]]
    pre_feas = [m.raw_feasibility_ratio for m in warm_hist.validations[:-1]]
    pre_opt = [m.optimal_solution_ratio for m in warm_hist.validations[:-1]]
    pre_ratio = [m.optimal_objective_ratio for m in warm_hist.validations[:-1]]

    with tempfile.TemporaryDirectory() as tmpdir:
        fork_ckpt = warm_trainer.save_checkpoint(Path(tmpdir) / "irismp_bce_fork.pt")
        traj = run_ccl_ablation_from_checkpoint(
            dataset_name="IrisMP",
            checkpoint_path=fork_ckpt,
            train_npz=dataset_dir / "irismp_train_opt.npz",
            val_npz=dataset_dir / "irismp_validation_opt.npz",
            extra_instances=extra_instances,
            eval_every_instances=eval_every_instances,
            ramp_instances=0,
            alpha_target=alpha_target,
            max_cycle_length=3,
            train_limit=3_000,
            val_limit=400,
            batch_size=batch_size,
            device=device,
            seed=seed,
        )

    return CCLAblationTrajectory(
        dataset_name="IrisMP",
        branch_instances=traj.branch_instances,
        no_ccl_instances=pre_inst + traj.no_ccl_instances,
        no_ccl_feasibility=pre_feas + traj.no_ccl_feasibility,
        no_ccl_opt_solutions=pre_opt + traj.no_ccl_opt_solutions,
        no_ccl_opt_obj_ratio=pre_ratio + traj.no_ccl_opt_obj_ratio,
        ccl_instances=pre_inst + traj.ccl_instances,
        ccl_feasibility=pre_feas + traj.ccl_feasibility,
        ccl_opt_solutions=pre_opt + traj.ccl_opt_solutions,
        ccl_opt_obj_ratio=pre_ratio + traj.ccl_opt_obj_ratio,
        alpha_target=alpha_target,
        max_cycle_length=3,
    )


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    threads = configure_cpu_threads(args.threads)
    logger.info("Configured PyTorch CPU threads=%d (CUDA=%s)", threads, torch.cuda.is_available())

    # 1. Meaningful embeddings (Fig. 1 & Fig. 13) using best trained IrisMP model
    emb_summary = generate_meaningful_embeddings_figures(
        iris_ckpt_path=args.iris_ckpt,
        dataset_dir=args.dataset_dir,
        figures_dir=args.figures_dir,
        device=args.device,
    )

    # 2. Section 4.1 comparison plots (if section4_1_results.json exists)
    if args.section41_json.exists():
        plot_section41_comparison_figures(args.section41_json, args.figures_dir)

    # 3. Table 3 + Fig. 5(a)-(b): Edge-weighted GCN ablation
    table3_results = run_table3_and_fig5ab_ablation(
        dataset_dir=args.dataset_dir,
        total_instances=args.table3_instances,
        eval_every_instances=args.table3_eval_every,
        batch_size=args.table3_batch_size,
        device=args.device,
        seed=args.seed,
        threads_per_worker=args.threads,
    )

    # 4. Fig. 5(c): Network depth sweep (1..40)
    depth_result = run_depth_ablation(
        dataset_dir=args.dataset_dir,
        depths=PAPER_DEPTH_GRID,
        total_instances=args.depth_instances,
        batch_size=args.depth_batch_size,
        device=args.device,
        seed=args.seed,
        threads_per_worker=args.threads,
    )
    plot_fig5(table3_results, depth_result, args.figures_dir / "fig5_gcn_variants_and_depth.png")

    # 5. Fig. 6(a)-(c): CCL ablation (RandomMP from 3M checkpoint + IrisMP pure-BCE fork)
    ccl_trajs: list[CCLAblationTrajectory] = []
    if args.random_last_ckpt.exists():
        traj_rand = run_ccl_ablation_from_checkpoint(
            dataset_name="RandomMP",
            checkpoint_path=args.random_last_ckpt,
            train_npz=args.dataset_dir / "randommp_train_opt.npz",
            val_npz=args.dataset_dir / "randommp_validation_opt.npz",
            extra_instances=args.ccl_random_extra,
            eval_every_instances=args.ccl_random_eval_every,
            ramp_instances=max(1, args.ccl_random_extra // 2),
            alpha_target=0.002,
            max_cycle_length=args.ccl_random_max_len,
            train_limit=400,
            val_limit=150,
            batch_size=args.ccl_random_batch_size,
            device=args.device,
            seed=args.seed,
        )
        ccl_trajs.append(traj_rand)
        plot_fig6(traj_rand, args.figures_dir / "fig6_ccl_randommp.png")

    traj_iris = run_irismp_ccl_ablation_fresh_fork(
        dataset_dir=args.dataset_dir,
        warmup_instances=args.ccl_iris_warmup,
        extra_instances=args.ccl_iris_extra,
        eval_every_instances=args.ccl_iris_eval_every,
        batch_size=args.ccl_iris_batch_size,
        alpha_target=0.001,
        device=args.device,
        seed=args.seed,
    )
    ccl_trajs.append(traj_iris)
    plot_fig6(traj_iris, args.figures_dir / "fig6_ccl_irismp.png")

    report = (
        "Section 4.2 Ablation Studies & Meaningful Embeddings — Jung & Keuper (2022) arXiv:2204.01366v1 (pgs 12-15)\n\n"
        + format_table3_and_ablations_log(table3_results, depth_result, ccl_trajs, emb_summary)
        + "\n"
    )
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    args.log_file.write_text(report, encoding="utf-8")
    logger.info("Saved formatted Section 4.2 ablation log to '%s'", args.log_file)

    payload = {
        "meaningful_embeddings": emb_summary,
        "table3": [asdict(r) for r in table3_results],
        "paper_table3": PAPER_TABLE3_RESULTS,
        "depth_ablation": asdict(depth_result),
        "ccl_ablations": [asdict(t) for t in ccl_trajs],
    }
    args.json_file.parent.mkdir(parents=True, exist_ok=True)
    args.json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved structured Section 4.2 JSON results to '%s'", args.json_file)
    print("\n" + report)
